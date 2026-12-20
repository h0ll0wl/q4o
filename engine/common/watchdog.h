// The boards have no swap and no OOM daemon: running out of memory freezes them until a power cycle.
#pragma once

// Starts a thread that reads MemAvailable every 100 ms and ends the process with _exit(75) below the floor.
// Call it before anything large is allocated. False if the first read fails. Once it runs, further calls change nothing: the
// first floor holds, and the lowest value is that of the whole process.
bool watchdog_start(int floor_mib, const char * meminfo_path = "/proc/meminfo");
int  watchdog_low_mib();  // the lowest value seen so far
int  mem_available_mib(); // right now; -1 if unreadable
