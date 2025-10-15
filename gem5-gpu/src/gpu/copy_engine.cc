/*
 * Copyright (c) 2011 Mark D. Hill and David A. Wood
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <cstring>
#include <iostream>
#include <limits>
#include <memory>

#include "arch/utility.hh"
#include "base/output.hh"
#include "debug/GPUCopyEngine.hh"
#include "gpu/copy_engine.hh"
#include "mem/page_table.hh"
#include "params/GPUCopyEngine.hh"
#include "sim/core.hh"
#include "sim/system.hh"

namespace gem5
{
//When we run SCons to build gem5, it scans all registered SimObjects (including your GPUCopyEngine Python class)
//and auto-generates the corresponding params/*.hh headers under the build directory.
// Those headers hold the Params structs 

//Modern gem5 expects the Params to be passed on by reference and not pointers 
GPUCopyEngine::GPUCopyEngine(const Params &p)
    //due to this change, we also changed the create() function at the bottom of this file 
    : ClockedObject(p),
      hostPort(name() + ".hostPort", this, 0),
      devicePort(name() + ".devicePort", this, 0),
      readPort(nullptr),
      writePort(nullptr),
      tickEvent(this),
      requestorId(p.sys->getRequestorId(this)),
      cudaGPU(p.gpu),
      cacheLineSize(p.cache_line_size),
      bufferDepth(p.buffering * p.cache_line_size),
      driverDelay(p.driver_delay),
      hostDTB(p.host_dtb),
      deviceDTB(p.device_dtb),
      readDTB(nullptr),
      writeDTB(nullptr),
      needToRead(false),
      needToWrite(false),
      currentReadAddr(0),
      currentWriteAddr(0),
      beginAddr(0),
      writeLeft(0),
      writeDone(0),
      readLeft(0),
      readDone(0),
      totalLength(0),
      curData(nullptr),
      readsDone(nullptr),
      running(false),
      memCpyStartTime(0),
      memCpyLength(0)
{
    DPRINTF(GPUCopyEngine, "Created copy engine\n");


    //We now no longer use the old Callback base, we register lamdas directly (in newer gem5's)
    //Callback Class provides the mechanism to handle these callbacks, 
    //allowing different components of the simulator to trigger and
    //respond to events, such as a cache controller notifying a sequencer when a data block is available. 

    //we have lifted this code from CEExitCallback::process() , we simply inlined it 
    registerExitCallback(
        [this, stats_filename = p.stats_filename]()
        {
            std::ostream *os = simout.find(stats_filename);
            if (!os)
                os = simout.create(stats_filename);
            cePrintStats(*os);
            *os << std::endl;
        });

    cudaGPU->registerCopyEngine(this);
}

//THIS DMA ENGINE RUNS ONLY IN TIMING MODE SO ATOMIC AND FUNCTIONAL PATHS PANIC

Tick GPUCopyEngine::CEPort::recvAtomic(PacketPtr pkt)
{
    panic("GPUCopyEngine::CEPort::recvAtomic() not implemented!\n");
    return 0;
}

void GPUCopyEngine::CEPort::recvFunctional(PacketPtr pkt)
{
    panic("GPUCopyEngine::CEPort::recvFunctional() not implemented!\n");
}

//recvTimingResp(PacketPtr) hands completed packets back to the engine (GPUCopyEngine::recvPacket).
bool GPUCopyEngine::CEPort::recvTimingResp(PacketPtr pkt)
{
    engine->recvPacket(pkt);
    return true;
}

void
GPUCopyEngine::CEPort::recvReqRetry()
{
    assert(outstandingPkts.size());

    DPRINTF(GPUCopyEngine, "Got a retry...\n");
    while (!outstandingPkts.empty() && sendTimingReq(outstandingPkts.front())) {
        DPRINTF(GPUCopyEngine, "Unblocked, sent blocked packet.\n");
        outstandingPkts.pop();
        // TODO: This should just signal the engine that the packet completed
        // engine should schedule tick as necessary. Need a test case
        if (!engine->tickEvent.scheduled()) {
            engine->schedule(engine->tickEvent, engine->nextCycle());
        }
    }
}

//if receiver is full then sendTiming returns false
//in that case we need to queue the packets on our own and then retry once we receive recvReqRetry()
//sendPacket(PacketPtr) wraps sendTimingReq, queueing the packet on failure so retries can flush it later.
void GPUCopyEngine::CEPort::sendPacket(PacketPtr pkt) {
    if (isStalled() || !sendTimingReq(pkt)) {
        DPRINTF(GPUCopyEngine, "sendTiming failed in sendPacket(pkt->req->getVaddr()=0x%x)\n", (unsigned int)pkt->req->getVaddr());
        setStalled(pkt);
    }
}

void GPUCopyEngine::finishMemcpy()
{
    running = false;
    readPort = writePort = nullptr;
    readDTB = writeDTB = nullptr;
    Tick total_time = curTick() - memCpyStartTime;
    numOperations++;
    operationTimeTicks += total_time;
    DPRINTF(GPUCopyEngine, "Total time was: %llu\n", total_time);
    memCpyStats.push_back(MemCpyStats(total_time, memCpyLength));
    cudaGPU->finishCopyOperation();
}

//when the downstream memory hierarchy completes a request and sends the response back up the port,
// gem5 invokes recvTimingResp; that method forwards the packet straight to the owning GPUCopyEngine::recvPacket().

//When the memory response comes back after being sent down the DMA port 
//then depending on whether it was a read or write it schedules a tick event either for reading and writing
void GPUCopyEngine::recvPacket(PacketPtr pkt)
{
    if (pkt->isRead()) {
        DPRINTF(GPUCopyEngine, "done with a read addr: 0x%x, size: %d\n", pkt->req->getVaddr(), pkt->getSize());
        pkt->writeData(curData + (pkt->req->getVaddr() - beginAddr));
        bytesRead += pkt->getSize();

        // set the addresses we just got as done
        for (int i = pkt->req->getVaddr() - beginAddr;
                i < pkt->req->getVaddr() - beginAddr + pkt->getSize(); i++) {
            readsDone[i] = true;
        }

        DPRINTF(GPUCopyEngine, "Data is: %d\n", *((int*) (curData + (pkt->req->getVaddr() - beginAddr))));
        if (readDone < totalLength) {
            DPRINTF(GPUCopyEngine, "Trying to write\n");
            needToWrite = true;
            if (!tickEvent.scheduled()) {
                schedule(tickEvent, nextCycle());
            }
        }

        // mark readDone as only the contiguous region
        while (readDone < totalLength && readsDone[readDone]) {
            readDone++;
        }

        if (readDone >= totalLength) {
            DPRINTF(GPUCopyEngine, "done reading!!\n");
            needToRead = false;
        }
    } else {
        DPRINTF(GPUCopyEngine, "done with a write addr: 0x%x\n", pkt->req->getVaddr());
        writeDone += pkt->getSize();
        bytesWritten += pkt->getSize();
        if (!(writeDone < totalLength)) {
            // we are done!
            DPRINTF(GPUCopyEngine, "done writing, completely done!!!!\n");
            needToWrite = false;
            delete[] curData;
            delete[] readsDone;
            curData = nullptr;
            readsDone = nullptr;
            finishMemcpy();
        } else {
            if (!tickEvent.scheduled()) {
                schedule(tickEvent, nextCycle());
            }
        }
    }

    //Since req is now a shared pointer -> we do not need manual deletions like before 
    //so we removed: delete pkt->req 
    delete pkt;
}

void GPUCopyEngine::tryRead()
{
    //Request is gem5 fundamental memory-transaction descriptor 
    //Every load/store/fetch gets wrapped in one -> it carries virtual/physical address,size,flags(cache hints,atmoics)
    //requesterID,timestamps etc, Shared Pointer owns the object, whereas normal pointer does own the object but just addresses it 

    //You can look up for this in src/mem/request.hh 
    RequestPtr req = std::make_shared<Request>();
    Request::Flags flags;
    Addr pc = 0;
    //unsigned block_size = port.peerBlockSize();

    if (readLeft <= 0) {
        DPRINTF(GPUCopyEngine, "WHY ARE WE HERE?\n");
        return;
    }

    int size;
    if (currentReadAddr % cacheLineSize) {
        size = cacheLineSize - (currentReadAddr % cacheLineSize);
        DPRINTF(GPUCopyEngine, "Aligning\n");
    } else {
        size = cacheLineSize;
    }
    size = readLeft > (size - 1) ? size : readLeft;

    //updated it, instead of masterID we use requestorId 
    req->setVirt(currentReadAddr, size, flags, requestorId, pc);

    DPRINTF(GPUCopyEngine, "trying read addr: 0x%x, %d bytes\n", currentReadAddr, size);

    //this BaseTLB and WholeTranslation state are gem5 classes 
    BaseTLB::Mode mode = BaseTLB::Read;

    WholeTranslationState *state =
            new WholeTranslationState(req, nullptr, nullptr, mode);
    DataTranslation<GPUCopyEngine*> *translation
            = new DataTranslation<GPUCopyEngine*>(this, state);

    //this is where the page table walk is done -> either the host or the device page table(encoded in readDTB)
    //here we get the physical address and then once the translation finishes -> finishTranslation get's a callback
    //That is GPUCopyEngine->finishTranslation(), this is where we pass the packets down to the readPort

    readDTB->beginTranslateTiming(req, translation, mode);

    currentReadAddr += size;

    readLeft -= size;

    if (!(readLeft > 0)) {
        needToRead = false;
        if (!tickEvent.scheduled()) {
            schedule(tickEvent, nextCycle());
        }
    } else {
        if (!readPort->isStalled() && !tickEvent.scheduled()) {
            schedule(tickEvent, nextCycle());
        }
    }
}

void GPUCopyEngine::tryWrite()
{
    if (writeLeft <= 0) {
        DPRINTF(GPUCopyEngine, "WHY ARE WE HERE (write)?\n");
        return;
    }

    int size;
    if (currentWriteAddr % cacheLineSize) {
        size = cacheLineSize - (currentWriteAddr % cacheLineSize);
        DPRINTF(GPUCopyEngine, "Aligning\n");
    } else {
        size = cacheLineSize;
    }
    size = writeLeft > size-1 ? size : writeLeft;

    if (readDone < size+(totalLength-writeLeft)) {
        // haven't read enough yet
        DPRINTF(GPUCopyEngine, "Tried to write when we haven't read enough\n");
        return;
    }

    RequestPtr req = std::make_shared<Request>();
    Request::Flags flags;
    Addr pc = 0;
    req->setVirt(currentWriteAddr, size, flags, requestorId, pc);

    assert(	(totalLength-writeLeft +size) <= readDone);
    uint8_t *data = new uint8_t[size];
    std::memcpy(data, &curData[totalLength-writeLeft], size);
    req->setExtraData((uint64_t)data);

    DPRINTF(GPUCopyEngine, "trying write addr: 0x%x, %d bytes, data %d\n", currentWriteAddr, size, *((int*)(&curData[totalLength-writeLeft])));

    BaseTLB::Mode mode = BaseTLB::Write;

    WholeTranslationState *state =
            new WholeTranslationState(req, nullptr, nullptr, mode);
    DataTranslation<GPUCopyEngine*> *translation
            = new DataTranslation<GPUCopyEngine*>(this, state);

    writeDTB->beginTranslateTiming(req, translation, mode);

    currentWriteAddr += size;

    writeLeft -= size;

    if (!(writeLeft > 0) && !tickEvent.scheduled()) {
        schedule(tickEvent, nextCycle());
    }
}

bool GPUCopyEngine::buffersFull() {
    unsigned amount_buffered = readDone - (totalLength - writeLeft);
    return (bufferDepth > 0) && (amount_buffered > bufferDepth);
}

void GPUCopyEngine::tick()
{
    if (!running) return;
    if (readPort->isStalled() && writePort->isStalled()) {
        DPRINTF(GPUCopyEngine, "Stalled\n");
    } else {
        if (needToRead && !readPort->isStalled() && !buffersFull()) {
            DPRINTF(GPUCopyEngine, "trying read\n");
            tryRead();
        }
        if (needToWrite && !writePort->isStalled() && ((totalLength - writeLeft) < readDone)) {
            DPRINTF(GPUCopyEngine, "trying write\n");
            tryWrite();
        }
    }
}


//this memcpy comes straight from the cudaGPU->memcpy() which get's triggered by do_operation in stream_manager
int GPUCopyEngine::memcpy(Addr src, Addr dst, size_t length, stream_operation_type type)
{
    //setting up the read and write (Master)ports(of CopyEngine) as well as the translation tables to be looked for reading and writing
    //this does not do the read operations, they are done in tryRead() above 
    //what it does is, it schedules the the tickevent of this class, which then triggers the engine->tick()
    //which then calls the tryRead()(which also reschedules it).  
    switch (type) {
    case stream_memcpy_host_to_device:
        readPort = &hostPort;
        readDTB = hostDTB;
        writePort = &devicePort;
        writeDTB = deviceDTB;
        break;
    case stream_memcpy_device_to_host:
        readPort = &devicePort;
        readDTB = deviceDTB;
        writePort = &hostPort;
        writeDTB = hostDTB;
        break;
    case stream_memcpy_device_to_device:
        readPort = &devicePort;
        readDTB = deviceDTB;
        writePort = &devicePort;
        writeDTB = deviceDTB;
        break;
    default:
        panic("Unknown stream memcpy type: %d!\n", type);
        break;
    }

    assert(length > 0);
    memCpyLength = length;
    assert(!running);
    running = true;

    DPRINTF(GPUCopyEngine, "Initiating copy of %d bytes from 0x%x to 0x%x\n", length, src, dst);
    memCpyStartTime = curTick();

    needToRead = true;
    needToWrite = false;

    currentReadAddr = src;
    currentWriteAddr = dst;

    beginAddr = src;

    readLeft = length;
    writeLeft = length;

    totalLength = length;

    readDone = 0;
    writeDone = 0;

    curData = new uint8_t[length];
    readsDone = new bool[length];
    for (int i = 0; i < length; i++) {
        curData[i] = 0;
        readsDone[i] = false;
    }

    if (!tickEvent.scheduled()) {
        schedule(tickEvent, nextCycle() + driverDelay);
    }

    return 0;
}

int GPUCopyEngine::memset(Addr dst, int value, size_t length)
{
    assert(!running && !readPort && !readDTB);
    readPort = &hostPort;
    readDTB = hostDTB;
    writePort = &devicePort;
    writeDTB = deviceDTB;

    assert(length > 0);
    running = true;

    DPRINTF(GPUCopyEngine, "Initiating memset of %d bytes at 0x%x to %d\n", length, dst, value);
    memCpyStartTime = curTick();
    memCpyLength = length;

    needToRead = false;
    needToWrite = true;

    currentWriteAddr = dst;

    readLeft = 0;
    writeLeft = length;

    totalLength = length;

    readDone = length;
    writeDone = 0;

    curData = new uint8_t[length];
    readsDone = new bool[length];
    for (int i = 0; i < length; i++) {
        curData[i] = value;
        readsDone[i] = true;
    }

    if (!tickEvent.scheduled()) {
        schedule(tickEvent, nextCycle() + driverDelay);
    }

    return 0;
}

/*

 * A Packet is used to encapsulate a transfer between two objects in
 * the memory system (e.g., the L1 and L2 cache).  (In contrast, a
 * single Request travels all the way from the requestor to the
 * ultimate destination and back, possibly being conveyed by several
 * different Packets along the way.)

*/

void
GPUCopyEngine::finishTranslation(WholeTranslationState *state)
{
    if (state->getFault() != NoFault) {
        panic("Translation encountered fault (%s) for address 0x%x", state->getFault()->name(), state->mainReq->getVaddr());
    }
    DPRINTF(GPUCopyEngine, "Finished translation of Vaddr 0x%x -> Paddr 0x%x\n", state->mainReq->getVaddr(), state->mainReq->getPaddr());
    PacketPtr pkt;
    if (state->mode == BaseTLB::Read) {
        pkt = new Packet(state->mainReq, MemCmd::ReadReq);
        pkt->allocate();
        readPort->sendPacket(pkt);
    } else if (state->mode == BaseTLB::Write) {
        pkt = new Packet(state->mainReq, MemCmd::WriteReq);
        uint8_t *pkt_data = (uint8_t *)state->mainReq->getExtraData();
        pkt->dataDynamic(pkt_data);
        writePort->sendPacket(pkt);
    } else {
        panic("Finished translation of unknown mode: %d\n", state->mode);
    }
    delete state;
}


//The old code overrode BaseMasterPort &getMasterPort() from MemObject to hand back hostPort or devicePort
//Now since we moved to ClockedObject from the MemoryObject we use below 
Port &GPUCopyEngine::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "host_port")
        return hostPort;
    else if (if_name == "device_port")
        return devicePort;
    else
        return ClockedObject::getPort(if_name, idx);
}

void GPUCopyEngine::regStats() {
    numOperations
        .name(name() + ".numOperations")
        .desc("Number of copy/memset operations")
        ;
    bytesRead
        .name(name() + ".opBytesRead")
        .desc("Number of copy bytes read")
        ;
    bytesWritten
        .name(name() + ".opBytesWritten")
        .desc("Number of copy/memset bytes written")
        ;
    operationTimeTicks
        .name(name() + ".opTimeTicks")
        .desc("Total time spent in copy/memset operations")
        ;
}

//GPUCopyEngineParams::create() is the factory hook that every SimObject exposes.
// During configuration, gem5 instantiates a GPUCopyEngineParams struct populated from Python,
// then calls params.create() to build the actual C++ object
GPUCopyEngine *GPUCopyEngineParams::create() const
{
    return new GPUCopyEngine(*this); 
    // Here we changed (this to *this) to accomodate the change due refactoring of constructor signature(look at GPUCopyEngine constructor)
}

void
GPUCopyEngine::cePrintStats(std::ostream &out)
{
    out << "copy engine frequency: " << frequency() / 1e9 << " GHz\n";
    out << "copy engine period: " << clockPeriod() << " ticks\n";

    Tick total_memcpy_ticks = 0;
    Tick total_memcpy_bytes = 0;
    Tick max_memcpy_ticks = 0;
    Tick min_memcpy_ticks = std::numeric_limits<Tick>::max();

    out << "memcpy times in ticks:\n";

    //there was change here on the basis of how stats are printed in gem5(functionally same)
    for (const auto &stats : memCpyStats) {
        out << stats.ticks << ", ";
        total_memcpy_ticks += stats.ticks;
        if (stats.ticks < min_memcpy_ticks)
            min_memcpy_ticks = stats.ticks;
        if (stats.ticks > max_memcpy_ticks)
            max_memcpy_ticks = stats.ticks;
    }
    out << "\n";

    const auto memcpy_cnt = static_cast<Tick>(memCpyStats.size());
    const Tick average_memcpy_ticks =
        memcpy_cnt ? total_memcpy_ticks / memcpy_cnt : 0;

    out << "memcpy sizes in bytes:\n";
    for (const auto &stats : memCpyStats) {
        out << stats.bytes << ", ";
        total_memcpy_bytes += stats.bytes;
    }
    out << "\n";

    if (memCpyStats.empty())
        min_memcpy_ticks = 0;

    out << "average ticks per memcpy = " << average_memcpy_ticks << "\n";
    out << "minimum ticks per memcpy = " << min_memcpy_ticks << "\n";
    out << "maximum ticks per memcpy = " << max_memcpy_ticks << "\n";
    out << "total memcpy ticks = " << total_memcpy_ticks << "\n";
    out << "total memcpy bytes = " << total_memcpy_bytes << "\n";
    out << "\n";
}

} // namespace gem5
