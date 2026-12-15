#ifndef GPGPUSIM_SM_POLICY_H
#define GPGPUSIM_SM_POLICY_H

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

// Opt-in, one QV100 per Accel-Sim process. No host delay is added to GPU time.
// Blocking request/response only on membership changes, never per cycle.
class sm_policy {
 public:
  sm_policy() : read_end(NULL), write_end(NULL), audit(NULL), cursor(0) {
    const char *value = getenv("ACCEL_SM_POLICY_FD");
    if (!value) return;
    int fd = atoi(value);
    if (fd < 3 || fcntl(fd, F_SETFD, FD_CLOEXEC) == -1) abort();
    read_end = fdopen(fd, "r");
    write_end = fdopen(fcntl(fd, F_DUPFD_CLOEXEC, 3), "w");
    audit = fopen("sm_ctas.log", "w");
    if (!read_end || !write_end || !audit) abort();
  }

  void change(char op, kernel_info_t *k, unsigned long long cycle,
              unsigned long long insn, unsigned n) {
    if (!read_end) return;
    if (op == '+') {
      active.push_back(k);
    } else {
      auto it = std::find(active.begin(), active.end(), k);
      if (it == active.end()) abort();
      active.erase(it);
    }
    fprintf(write_end, "%c %llu %llu %u %llu %u %u %s\n", op, cycle, insn,
            k->get_uid(), (unsigned long long)k->get_streamID(),
            k->num_blocks(), n, k->name().c_str());
    fflush(write_end);
    fprintf(audit, "event %c %u\n", op, k->get_uid());
    owners.resize(n);
    used.resize(n);
    for (unsigned i = 0; i < n; ++i) {
      unsigned uid;
      if (fscanf(read_end, "%u", &uid) != 1) abort();
      owners[i] = NULL;
      for (auto candidate : active)
        if (uid && candidate->get_uid() == uid) owners[i] = candidate;
      if (uid && !owners[i]) abort();
    }
    for (auto candidate : active)
      if (std::find(owners.begin(), owners.end(), candidate) == owners.end())
        abort();
  }

  FILE *read_end, *write_end, *audit;
  unsigned cursor;
  std::vector<kernel_info_t *> active, owners;
  std::vector<unsigned char> used;
};

inline sm_policy &current_sm_policy() {
  static sm_policy controller;
  return controller;
}
#endif
