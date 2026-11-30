"""Argument conversion helpers (strings -> C++ enums)"""

from __future__ import annotations

def enum(enum_cls, value, what):
    """Accept a string or an enum value of enum_cls, return the enum value"""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return getattr(enum_cls, value)
        except AttributeError:
            pass
    valid = ", ".join(repr(k) for k in enum_cls.__members__)
    raise ValueError(f"Invalid {what} {value!r}; expected one of {valid}")

def pair(v, what = "value"):
    """Accept a scalar (used for both edges / directions) or a pair"""
    if isinstance(v, str) or not hasattr(v, "__len__"):
        return (v, v)
    if len(v) != 2:
        raise ValueError(f"Invalid {what} {v!r}; expected a pair")
    return (v[0], v[1])

def bc(enum_cls, value):
    """
    Convert boundary conditions to ((x lower, x upper), (y lower, y upper))

    Accepts a single type, used for all edges (e.g. 'periodic'), or (x, y),
    where x and y can be a single type (both edges) or a (lower, upper) pair
    """
    if isinstance(value, str) or isinstance(value, enum_cls):
        value = (value, value)
    x, y = value
    x, y = pair(x, "boundary"), pair(y, "boundary")
    conv = lambda v: enum(enum_cls, v, "boundary type")
    return ((conv(x[0]), conv(x[1])), (conv(y[0]), conv(y[1])))

def bc_update(enum_cls, current, x = None, y = None):
    """Update boundary conditions along x and / or y"""
    cx, cy = current
    conv = lambda v: enum(enum_cls, v, "boundary type")
    if x is not None:
        x = pair(x, "boundary")
        cx = (conv(x[0]), conv(x[1]))
    if y is not None:
        y = pair(y, "boundary")
        cy = (conv(y[0]), conv(y[1]))
    return (cx, cy)

def set_bc_method(enum_cls, xname = "x", yname = "y"):
    """Build a set_bc() method for a class with a `bc` property"""
    def set_bc(self, bc_ = None, **kwargs):
        x = kwargs.pop(xname, None)
        y = kwargs.pop(yname, None)
        if kwargs:
            raise TypeError(f"set_bc(): invalid arguments {tuple(kwargs)}")
        if bc_ is not None:
            if x is not None or y is not None:
                raise ValueError(f"give either bc or {xname} / {yname}, not both")
            self.bc = bc(enum_cls, bc_)
        else:
            self.bc = bc_update(enum_cls, self.bc, x, y)
    set_bc.__doc__ = f"""Set boundary conditions

        Either give all of them, e.g. `set_bc('periodic')` or
        `set_bc((({xname} lower, {xname} upper), ({yname} lower, {yname} upper)))`,
        or only one direction, e.g. `set_bc({xname} = 'pec')` or
        `set_bc({xname} = ('pec', 'none'))`.
        """
    return set_bc

def set_params(obj, kwargs):
    """Set object attributes from keyword arguments"""
    for k, v in kwargs.items():
        if not hasattr(obj, k):
            raise TypeError(f"{type(obj).__name__}: invalid parameter {k!r}")
        setattr(obj, k, v)
