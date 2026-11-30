#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

static int at_path(int fd, const char *variable) {
    const char *expected = getenv(variable);
    if (!expected)
        return 0;
    char proc_path[64], target[PATH_MAX];
    snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
    ssize_t length = readlink(proc_path, target, sizeof(target) - 1);
    if (length < 0)
        return 0;
    target[length] = '\0';
    return strcmp(target, expected) == 0;
}

int flock(int fd, int operation) {
    int (*real_flock)(int, int) = dlsym(RTLD_NEXT, "flock");
    if (operation == (LOCK_EX | LOCK_NB) && at_path(fd, "TEST_GENERATION_DIRECTORY")) {
        puts("gc finished proc scan");
        fflush(stdout);
        if (getchar() != '\n')
            _exit(90);
    }
    if (operation == LOCK_SH && at_path(fd, "TEST_GC_LOCK")) {
        // Signal only after confirming that the Launcher has to wait for GC.
        if (real_flock(fd, LOCK_SH | LOCK_NB) != -1 || errno != EWOULDBLOCK)
            _exit(91);
        FILE *marker = fopen(getenv("TEST_LAUNCHER_WAITING"), "w");
        if (!marker || fclose(marker) != 0)
            _exit(92);
    }
    return real_flock(fd, operation);
}
