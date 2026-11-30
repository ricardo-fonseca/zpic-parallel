#pragma once

#include <iostream>
#include <string>
#include <cstdlib>
#include <stdexcept>
#include <source_location>

namespace util {

/**
 * @brief Fatal error, outputs message and aborts the code
 * 
 * @note Single GPU (non-MPI) replacement for mpi::fatal(). The program is
 *       terminated with std::exit(1).
 * 
 * @note If ZPIC_FATAL_THROWS is defined (e.g. when building a Python
 *       wrapper), a std::runtime_error is thrown instead, so that the calling
 *       program (e.g. a Python session) is not terminated.
 * 
 * @param msg       Message to print
 * @param location  (optional) source_location object, defaults to where the function was called
 */
[[noreturn]] inline void fatal(const std::string& msg, 
    const std::source_location location =
          std::source_location::current()) {

#ifdef ZPIC_FATAL_THROWS
    throw std::runtime_error( msg + " (" + location.file_name() + ':' +
        std::to_string( location.line() ) + ")" );
#else
    std::cerr << "(* fatal *) " << msg << '\n'
              << "(* fatal *) " << location.file_name() << ':' << location.line()
              << " " << location.function_name() << '\n'
              << "(* fatal *) aborting..." << std::endl;
    std::exit(1);
#endif
}

}
