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

#ifndef __GPGPU_COPY_ENGINE_HH__
#define __GPGPU_COPY_ENGINE_HH__

#include <cstdint>
#include <queue>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "cpu/translation.hh"
#include "mem/port.hh"
#include "mem/request.hh"
#include "params/GPUCopyEngine.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"
#include "stream_manager.h"

class ShaderTLB;

namespace gem5
{

class CudaGPU;
//CudaGPU holds a pointer to an object of type GPUCopyEngine 
//And we register the GPUCopyEngine with the CudaGPU through cudaGPU->registerCopyEngine(this)
class GPUCopyEngine : public ClockedObject
{
  private:
    using Params = GPUCopyEngineParams; 
    // this GPUCopyEngineParams is the C++ parameter object gem5 generates from the python SimObject definition
    //When we define GPUCopyEngine in GPUCopyEngine.py. Gem5 build system produces a corresponding 
    //struct GPUCopyEngineParams (holds every configurable field declared in python)

    class CEPort : public MasterPort
    {
      //The copy engine does not need a slave port since all the coordination comes in through function calls
      //rather than inbound packets. Once a copy is queued, the engine purely behaves as a DMA master
      friend class GPUCopyEngine;

      private:
        GPUCopyEngine *engine;

        /// holds packets that failed to send for retry
        std::queue<PacketPtr> outstandingPkts;

        int idx;

      public:
        CEPort(const std::string &_name, GPUCopyEngine *_proc, int _idx)
            : MasterPort(_name, _proc), engine(_proc), idx(_idx)
        {}

      protected:
        bool recvTimingResp(PacketPtr pkt) override;
        void recvReqRetry() override;
        Tick recvAtomic(PacketPtr pkt) override;
        void recvFunctional(PacketPtr pkt) override;
        void setStalled(PacketPtr pkt) { outstandingPkts.push(pkt); }
        bool isStalled() const { return !outstandingPkts.empty(); }
        void sendPacket(PacketPtr pkt);
    };

    CEPort hostPort;
    CEPort devicePort;

    // Depending on memcpy type, these point to the appropriate ports
    CEPort *readPort;
    CEPort *writePort;

    class TickEvent : public Event
    {
        friend class GPUCopyEngine;

      private:
        GPUCopyEngine *engine;

      public:
        TickEvent(GPUCopyEngine *_engine): Event(CPU_Tick_Pri), engine(_engine){}
        void process() override { engine->tick(); }
        const char *description() const override { return "GPUCopyEngine tick"; }
    };

    TickEvent tickEvent;
    //MasterID, is no longer the primary method for identifying memory requestors in the gem5 simulator
    //we replaced MasterID by requesterID
    RequestorID requestorId;

  private:
    CudaGPU *cudaGPU;

    unsigned cacheLineSize;
    unsigned bufferDepth;
    bool buffersFull();
    void tick();

    int driverDelay;

    // Pointers to the actual TLBs, we are just telling it to use the global ShaderTLB 
    ::ShaderTLB *hostDTB;
    ::ShaderTLB *deviceDTB;

    //hostDTB is initialised from host_dtb parameter in GPUCopyEngine 
    //It is built as ShaderTLB(access_host_pagetable = True) so the ShaderTLB instance always walks the CPU system page Tables
    //whereas deviceDTB comes from device_dtb defaults to plain ShaderTLB() -> serves the GPU address space

    // GPU address translation has very different needs—dozens of outstanding translations per warp,
    // SIMT-aware coalescing, interaction with GPGPU-Sim’s memory model etc, hence we cannot use Gem5 system TLBs

    // Pointers set as appropriate for memory space during a memcpy
    ::ShaderTLB *readDTB;
    ::ShaderTLB *writeDTB;

    bool needToRead;
    bool needToWrite;
    Addr currentReadAddr;
    Addr currentWriteAddr;
    Addr beginAddr;
    Tick writeLeft;
    Tick writeDone;
    Tick readLeft;
    Tick readDone;
    Tick totalLength;

    uint8_t *curData;
    bool *readsDone;
    bool running;

    void tryRead();
    void tryWrite();
    void finishMemcpy();

    Tick memCpyStartTime;
    size_t memCpyLength;

    class MemCpyStats
    {
      public:
        MemCpyStats(Tick _ticks, size_t _bytes) : ticks(_ticks), bytes(_bytes) {}
        Tick ticks;
        size_t bytes;
    };
    std::vector<MemCpyStats> memCpyStats;

  public:
    GPUCopyEngine(const Params &p);
    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
    void finishTranslation(WholeTranslationState *state);
    int memcpy(Addr src, Addr dst, size_t length, stream_operation_type type);
    int memset(Addr dst, int value, size_t length);
    void recvPacket(PacketPtr pkt);

    /** This function is used by the page table walker to determine if it could
     * translate the a pending request or if the underlying request has been
     * squashed. This always returns false for the GPU as it never
     * executes any instructions speculatively.
     * @ return Is the current instruction squashed?
     */
    bool isSquashed() const { return false; }

    void cePrintStats(std::ostream &out);


    //Stats::Scalar was deprecated -> gem5 stats live under gem5::Statistics, so using statistics::Scalar
    statistics::Scalar numOperations;
    statistics::Scalar bytesRead;
    statistics::Scalar bytesWritten;
    statistics::Scalar operationTimeTicks;
    void regStats() override;
};

} // namespace gem5

#endif
