#pragma once

#ifndef Lyhong_Percore_sim
#include <cstdlib>
#include <cstring>
inline bool lyhong_percore_power_enabled() {
  static const bool enabled = !std::getenv("ACCELWATTCH_AGGREGATE_REFERENCE") ||
      std::strcmp(std::getenv("ACCELWATTCH_AGGREGATE_REFERENCE"), "1") != 0;
  return enabled;
}
#define Lyhong_Percore_sim lyhong_percore_power_enabled()
#endif

#ifndef Sim_Num_core
#define Sim_Num_core 80 
#endif

#ifndef Percore_detail
#define Percore_detail 0
#endif
