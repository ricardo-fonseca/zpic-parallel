#pragma once

#include <mpi.h>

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
 * @note MPI version: the whole parallel job is terminated with MPI_Abort(),
 *       so this may be called from a single MPI process. It may also be
 *       called from inside an OpenMP parallel region; if several threads
 *       fail at once, only the first one prints a message.
 *
 * @note If ZPIC_FATAL_THROWS is defined, errors raised outside OpenMP
 *       parallel regions throw a std::runtime_error instead (as in the
 *       non-MPI versions). The other MPI processes are not notified, so the
 *       caller must handle the error on all processes, or abort the job.
 *       Exceptions cannot leave a parallel region, so errors raised inside
 *       one still abort the code.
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

#ifdef _OPENMP
    #pragma omp critical (util_fatal)
#endif
    {
        std::cerr << "(* fatal *) " << msg << '\n'
                  << "(* fatal *) " << location.file_name() << ':' << location.line()
                  << " " << location.function_name() << '\n'
                  << "(* fatal *) aborting..." << std::endl;
        MPI_Abort( MPI_COMM_WORLD, 1 );
    }

    // unreachable (MPI_Abort does not return), silences noreturn analysis
    std::abort();
}

}
