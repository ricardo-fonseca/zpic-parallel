#pragma once

/**
 * @brief Type of an axis of the global simulation domain
 *
 * Set when the simulation object is created, since it determines the
 * parallel partition (periodic or not) and the memory layout (e.g. the
 * number of guard cells for the moving window).
 *
 * - periodic:      periodic boundaries
 * - bounded:       non periodic boundaries; the boundary condition on each
 *                  edge (open, conducting walls, ...) is set separately for
 *                  the fields, current and particles (set_bc())
 * - moving_window: moving window (open boundaries), only allowed along x
 *                  (z in cylindrical geometry)
 */
enum class axis_type { periodic, bounded, moving_window };

/**
 * @brief Axis types of a 2D simulation domain (default periodic)
 *
 *      simulation sim( ntiles, tile_dims, box, dt, partition,
 *          { .x = axis_type::moving_window } );
 */
struct axes2 {
    axis_type x = axis_type::periodic;
    axis_type y = axis_type::periodic;
};

/**
 * @brief Axis types of a 3D simulation domain (default periodic)
 *
 *      simulation sim( ntiles, tile_dims, box, dt, partition,
 *          { .x = axis_type::moving_window } );
 */
struct axes3 {
    axis_type x = axis_type::periodic;
    axis_type y = axis_type::periodic;
    axis_type z = axis_type::periodic;
};
