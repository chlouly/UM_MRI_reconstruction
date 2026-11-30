#####################################################################################
#                                                                                   #
#   Function Decorator Definitions                                                  #
#       - validate():       Handles standard input validation for reconstruction    #
#                           uction functions. E.g. recon() in './recon.py' and      #
#                           gen_smaps() in './smaps/py'.                            #
#       - timed():          Times the execution of a function and prints            #
#                           to stdout.                                              #
#                                                                                   #
#   University of Michigan                                                          #
#   Christopher Louly - 2026                                                        #
#                                                                                   #
#####################################################################################



# IMPORTS
import inspect
from functools import wraps
from collections.abc import Iterable
from numbers import Number
from time import perf_counter
from typing import Any, Literal, get_origin, get_args, Union
from types import UnionType

# EXPORTS
__all__ = ["validate", "timed"]



# INPUT VALIDATION DECORATOR DEFINITION
def _validate_type(value, expected):
    """
        Helper Function that makes sure 'value' is datatype 'expected'.
    """
    origin = get_origin(expected)
    args = get_args(expected)

    # Any
    if expected is Any:
        return True

    # Union / Optional
    if origin in (Union, UnionType):
        return any(_validate_type(value, t) for t in args)

    # Literal
    if origin is Literal:
        return value in args and any(type(value) is type(v) for v in args if value == v)

    # Iterable[T]
    if origin is Iterable:
        return isinstance(value, Iterable) and all(
            _validate_type(v, args[0]) for v in value
        )

    # Other generic types
    if origin is not None:
        return isinstance(value, origin)

    # Unannotated
    if expected is inspect.Parameter.empty:
        return True

    # Regular types / ABCs
    return isinstance(value, expected)

def validate(func, validate=True):
    r"""
        Input Validation Decorator Function
        
        validate() takes a function as input ('func'), and returns another function 'wrapper'.
        The new function 'wrapper' is essentially 'func' composed with an input validation function.

        So calling:
            wrapper(inputs)
        Is the same as calling:
            validate(func)(inputs)

        Where the new wrapper function:
            1. Checks the datatype of the function inputs, and raises a TypeError if an input datatype is
               not accepted.
            2. Makes sure some special values are reasonable (strictly positive, paths exist, etc.), and
               raises a ValueError if not.
            3. Calls func(inputs) and returns its output

        Inputs:
            func:       The callable function to be wrapped.
            validate:   Bool that controls wether we're actually validating inputs or not. If the wrapper will
                        be called many times, this validation can become a performance bottleneck.
                        If validate == True: The wrapped function follows the steps shown above.
                        If validate == False: The original function is returned (no wrapper),
                        So validate(func, False) returns func. The default value is True.

        Usage:
            # Using validate() as a decorator:
                        # You can use @validate(flag) here if you want to toggle validation. 
            @validate   # This should NOT be toggled dynamically ().             
            def func(*args, **kwargs):      
                ...                       

            # Using validate() as a function: 
            wrapped = validate(func)
            r = wrapped(inputs) 
    """

    # Are we validating function inputs?
    if not validate:
        # No, we are not.
        # This can healp eliminate some overhead of the function
        # call, for cases where speed is very important and the wrapped
        # function is called repeatedly.
        return func

    # Inspect the function signature, to see what we're validating.
    sig = inspect.signature(func)

    # Wrapper Definition
    @wraps(func)
    def wrapper(*args, **kwargs):
        r"""
            This is the wrapper function that actually gets returned
            when validate(func) is called (or when @validate is added to the
            top of a function definition). This is returned only if validate==True.
        """

        # Bind all arguments to their names
        bound_args = sig.bind(*args, **kwargs)

        # Loop through each parameter and 
        for name, value in bound_args.arguments.items():
            expected = sig.parameters[name].annotation

            if expected is inspect.Parameter.empty:
                continue

            if not _validate_type(value, expected):
                raise TypeError(
                    f"Argument '{name}' must be of type "
                    f"{expected}, got {type(value).__name__}."
                )

        return func(*args, **kwargs)
        

    return wrapper



# TIMER DECORATOR DEFINITION
def timed(func):
    r"""
        Timer Decorator Function.

        timed() takes a function as input ('func'), and returns another function 'wrapper'.
        The new function 'wrapper' is essentially 'func' composed with a timer function.

        So calling:
            wrapper(inputs)
        Is the same as calling:
            timer(func)(inputs)

        Where timer() records the current time, executes func(inputs), records the new time,
        prints the difference of the two times to stdout, and finally returns the output of
        func(inputs). If 'inputs' does not have the argument verbose=True, then the timing is
        skipped entirely, and timer() essentially does nothing ('wrapper' is effectively the same
        as 'func').
        
        Usage:
            # Using timed() as a decorator:
            @timed                           
            def func(*args, **kwargs):      
                ...                       

            # Using timed() as a function: 
            wrapped = timed(func)
            r = wrapped(inputs) 
    """
    sig = inspect.signature(func)
    verbose_idx = list(sig.parameters).index("verbose") if "verbose" in sig.parameters else None

    @wraps(func)
    def wrapper(*args, **kwargs):
        r"""
            This is the wrapper function that actually gets returned
            when timed(func) is called (or when @timed is added to the
            top of a cunction definition).
        """
        verbose = kwargs.get("verbose", args[verbose_idx] if verbose_idx is not None and len(args) > verbose_idx else False)
        if verbose:
            # verbose was present and True in the function
            # input arguments, so we do the actual timing stuff
            print(f"{func.__name__}() - BEGIN:", flush=True)

            start = perf_counter()
            out = func(*args, **kwargs)
            eval_time = perf_counter() - start
            
            mins, secs = divmod(eval_time, 60)
            hours, mins = divmod(mins, 60)

            if hours >= 1:
                duration = f"{int(hours)}:{int(mins):02d}:{secs:06.3f}"
            elif mins >= 1:
                duration = f"{int(mins)}:{secs:06.3f}"
            else:
                duration = f"{secs:.3f}s"

            print(f"{func.__name__}() - TOOK: {duration}", flush=True)
            return out
        else:
            # verbose was either not present or False in the function
            # inputs, so we dont do any timing and just return the output
            # of the function
            return func(*args, **kwargs)

    return wrapper
