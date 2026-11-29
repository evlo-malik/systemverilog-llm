/* Sample the macOS kernel's physical-footprint counters for one training process. */
#include <errno.h>
#include <inttypes.h>
#include <libproc.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: footprint TRAINER_PID\n");
        return 2;
    }
    char *end = NULL;
    long pid = strtol(argv[1], &end, 10);
    if (*end || pid < 1 || pid > INT_MAX)
        return 2;

    struct rusage_info_v4 usage;
    unsigned samples = 0;
    puts("utc_unix_s,current_process_bytes,lifetime_peak_process_bytes");
    while (proc_pid_rusage((int)pid, RUSAGE_INFO_V4, (rusage_info_t *)&usage) == 0) {
        printf("%lld,%" PRIu64 ",%" PRIu64 "\n", (long long)time(NULL),
               usage.ri_phys_footprint, usage.ri_lifetime_max_phys_footprint);
        fflush(stdout);
        samples++;
        sleep(2);
    }
    if (!samples || errno != ESRCH) {
        perror("proc_pid_rusage");
        return 1;
    }
    return 0;
}
