#ifndef GPU_CACHE_GEM5_H_
#define GPU_CACHE_GEM5_H_

#include "gpu-cache.h"

class l1icache_gem5 : public read_only_cache {
 public:
  l1icache_gem5(gpgpu_sim *gpu, const char *name, cache_config &config,
                int core_id, int type_id, mem_fetch_interface *memport,
                enum mem_fetch_status status, enum cache_gpu_level level);

  enum cache_request_status access(new_addr_type addr, mem_fetch *mf,
                                   unsigned time,
                                   std::list<cache_event> &events) override;
  void cycle() override;

 private:
  gpgpu_sim *m_gpu;
  unsigned m_sid;
};

#endif  // GPU_CACHE_GEM5_H_
