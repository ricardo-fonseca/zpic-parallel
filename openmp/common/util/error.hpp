#pragma once

#include <iostream>
#include <string>
#include <cstdlib>
#include <stdexcept>
#include <source_location>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace util {

/**
 * @brief Fatal error, outputs message and aborts the code
 * 
 * @note Serial / OpenMP replacement for mpi::fatal(). The program is
 *       terminated with std::abort(), not std::exit(): this may be called
 *       from inside an OpenMP parallel region, where std::exit() is unsafe
 *       (static destructors would run while other threads are still active).
 *       If several threads fail at once, only the first one prints a message.
 * 
 * @note If ZPIC_FATAL_THROWS is defined (e.g. when building the Python
 *       wrapper), errors raised outside OpenMP parallel regions throw a
 *       std::runtime_error instead, so that the calling program (e.g. a
 *       Python session) is not terminated. Exceptions cannot leave a
 *       parallel region, so errors raised inside one still abort the code.
 * 
 * @param msg       Message to print
 * @param location  (optional) source_location object, defaults to where the function was called
 */
[[noreturn]] inline void fatal(const std::string& msg, 
    const std::source_location location =
          std::source_location::current()) {

#ifdef ZPIC_FATAL_THROWS
    #ifdef _OPENMP
    const bool in_parallel = omp_in_parallel();
    #else
    const bool in_parallel = false;
    #endif
    if ( ! in_parallel ) {
        throw std::runtime_error( msg + " (" + location.file_name() + ':' +
            std::to_string( location.line() ) + ")" );
    }
#endif

    #pragma omp critical (util_fatal)
    {
        std::cerr << "(* fatal *) " << msg << '\n'
                  << "(* fatal *) " << location.file_name() << ':' << location.line()
                  << " " << location.function_name() << '\n'
                  << "(* fatal *) aborting..." << std::endl;
        std::abort();
    }

    // unreachable, silences noreturn analysis
    std::abort();
}

}
