"""Code time profiling."""

from typing import Callable

import time


def timer(function: Callable) -> Callable:
    """Wrap a function with its runtime."""
    
    def wrapper(*args, **kwargs):
        ti = time.perf_counter()
        result = function(*args, **kwargs)
        tf = time.perf_counter()
        runtime = tf - ti
        return result, runtime, function.__name__

    return wrapper


def time_info(functions: list[Callable]) -> None:
    """Check average runtime."""
    print("Average time (# calls):")
    for func in functions:
        res, call_time, name = func()
        calls = min(2 + int(1 / call_time), 1000)
        total_time = 0
        for _ in range(calls):
            _, time, _ = func()
            total_time += time
        avg_time = total_time / calls * 1e3
        unit = "µs" if avg_time < 1 else "ms"
        avg_time *= 1e3 if avg_time < 1 else 1
        print(f"{avg_time:8.3f} {unit} - {name} ({calls})")
    print()


def compile_time(functions: list[Callable]) -> None:
    """Check first-instance runtime."""
    print("Compile time:")
    for func in functions:
        res, compile_time, name = func()
        compile_time *= 1e3
        print(f"{compile_time:8.3f} ms - {name}")
    print()
