#pragma once
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

typedef uint32_t UINT;
typedef uint32_t UINT32;
typedef uint64_t UINT64;
typedef int64_t INT64;
typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;
typedef uint8_t BYTE;
typedef float FLOAT;
typedef unsigned long DWORD;

#define __forceinline inline
#define __stdcall
#define BASECODEDLL_API
#define _atoi64 atoll
#define ZeroMemory(ptr, sz) memset((ptr), 0, (sz))
#define CopyMemory(dst, src, sz) memcpy((dst), (src), (sz))

// Fast lock-free thread-local PRNG replacing macOS libc rand() (which takes a global lock).
// Uniform in [0, RAND_MAX] (0x7fffffff), deterministically seeded per thread from prov_srand().
inline uint64_t prov_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct ProvRngState {
    uint64_t s0 = 0x123456789abcdef0ULL;
    uint64_t s1 = 0xfedcba9876543210ULL;
    bool initialized = false;
};

inline atomic<uint64_t>& prov_global_seed_base() {
    static atomic<uint64_t> base{0x9e3779b97f4a7c15ULL};
    return base;
}
inline atomic<uint64_t>& prov_thread_counter() {
    static atomic<uint64_t> ctr{1};
    return ctr;
}
inline ProvRngState& prov_tls_rng() {
    thread_local ProvRngState st;
    if (!st.initialized) {
        uint64_t id = prov_thread_counter().fetch_add(1, memory_order_relaxed);
        uint64_t seed = prov_global_seed_base().load(memory_order_relaxed) ^ (id * 0xd6e8feb86659fd93ULL);
        st.s0 = prov_splitmix64(seed);
        st.s1 = prov_splitmix64(st.s0 + 0x9e3779b97f4a7c15ULL);
        if (st.s0 == 0 && st.s1 == 0) st.s0 = 1;
        st.initialized = true;
    }
    return st;
}
inline void prov_srand(uint64_t seed) {
    prov_global_seed_base().store(seed, memory_order_relaxed);
    prov_thread_counter().store(1, memory_order_relaxed);
    ProvRngState& st = prov_tls_rng();
    st.s0 = prov_splitmix64(seed);
    st.s1 = prov_splitmix64(st.s0 + 0x9e3779b97f4a7c15ULL);
    if (st.s0 == 0 && st.s1 == 0) st.s0 = 1;
    st.initialized = true;
}
inline void prov_srand_thread(uint64_t seed) {
    ProvRngState& st = prov_tls_rng();
    st.s0 = prov_splitmix64(seed);
    st.s1 = prov_splitmix64(st.s0 + 0x9e3779b97f4a7c15ULL);
    if (st.s0 == 0 && st.s1 == 0) st.s0 = 1;
    st.initialized = true;
}
inline int prov_rand() {
    ProvRngState& st = prov_tls_rng();
    uint64_t x = st.s0;
    uint64_t const y = st.s1;
    st.s0 = y;
    x ^= x << 23;
    st.s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
    uint64_t res = st.s1 + y;
    return static_cast<int>((res >> 33) & 0x7fffffffULL);
}

#define rand() prov_rand()
#define srand(x) prov_srand(static_cast<uint64_t>(x))

inline uint32_t timeGetTime() {
    auto now = chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint32_t>(chrono::duration_cast<chrono::milliseconds>(now).count());
}

// Forward declarations matching Engine/Core/ClassList.h
class String;
class UnicodeString {
public:
    UINT Length() const { return 0; }
    uint16_t operator[](UINT) const { return 0; }
};
struct Vec2i {
    int x, y;
    Vec2i() : x(0), y(0) {}
    Vec2i(int _x, int _y) : x(_x), y(_y) {}
};
struct Vec3f {
    float x, y, z;
    Vec3f() : x(0), y(0), z(0) {}
    Vec3f(float _x, float _y, float _z) : x(_x), y(_y), z(_z) {}
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
};
struct Vec4f {
    float x, y, z, w;
    Vec4f() : x(0), y(0), z(0), w(0) {}
    Vec4f(float _x, float _y, float _z, float _w) : x(_x), y(_y), z(_z), w(_w) {}
};

void PersistentSignalError(const char *Description);
void PersistentSignalError(const String &Description);
void PersistentAssert(bool Statement, const char *Description);
void PersistentAssert(bool Statement, const String &Description);
#define DebugOnlyAssert(x, y)
#define Assert(x, y)
#define SignalError(x) PersistentSignalError(x)

#include "Engine/Core/Vector.h"
#include "Engine/Core/Stdhdr.h"
#include "Engine/Core/Grid.h"
#include "Engine/Core/String.h"
#include "Engine/Utility/ParameterFile.h"

namespace Console {
    extern bool quiet;
    void WriteLine(const String &S);
    void WriteLine(const char *S);
    void WriteString(const String &S);
    void WriteString(const char *S);
}

class Clock {
public:
    Clock() { Start(); }
    void Start() { _start = chrono::steady_clock::now(); }
    double Elapsed() {
        auto now = chrono::steady_clock::now();
        return chrono::duration<double>(now - _start).count();
    }
private:
    chrono::steady_clock::time_point _start;
};

class ThreadLocalStorage {};

class WorkerThreadTask {
public:
    virtual ~WorkerThreadTask() {}
    virtual void Run(ThreadLocalStorage *threadLocalStorage) = 0;
};

template <class T> class TaskList {
public:
    void InsertTask(T task) {
        lock_guard<mutex> g(_lock);
        _tasks.PushEnd(task);
    }
    bool Done() {
        lock_guard<mutex> g(_lock);
        return _tasks.Length() == 0;
    }
    UINT TasksLeft() {
        lock_guard<mutex> g(_lock);
        return _tasks.Length();
    }
    bool GetNextTask(T &nextTask) {
        lock_guard<mutex> g(_lock);
        if (_tasks.Length() == 0) return false;
        nextTask = _tasks.Last();
        _tasks.PopEnd();
        return true;
    }
private:
    mutex _lock;
    Vector<T> _tasks;
};

class ThreadPool {
public:
    void Init(UINT threadCount) { _threadCount = threadCount > 0 ? threadCount : 1; }
    void Go(TaskList<WorkerThreadTask*> &tasks, bool useConsole = true) {
        (void)useConsole;
        uint64_t base = prov_global_seed_base().load(memory_order_relaxed);
        vector<thread> threads;
        threads.reserve(_threadCount);
        for (UINT i = 0; i < _threadCount; i++) {
            uint64_t workerSeed = prov_splitmix64(base ^ (prov_thread_counter().fetch_add(1, memory_order_relaxed) * 0xa0761d6478bd642fULL));
            threads.emplace_back([&tasks, workerSeed]() {
                prov_srand_thread(workerSeed);
                WorkerThreadTask *task = nullptr;
                while (tasks.GetNextTask(task)) {
                    task->Run(nullptr);
                    delete task;
                }
            });
        }
        for (auto &t : threads) t.join();
    }
private:
    UINT _threadCount = 1;
};
