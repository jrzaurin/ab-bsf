"""Small shared helpers."""

import functools
import inspect
from collections.abc import Callable

__all__ = ["alias_params"]


def alias_params(**aliases: str | list[str]) -> Callable:
    """
    Let a function accept alternative names for some of its parameters.

    ``@alias_params(p1="mean1", n1="n_control")`` means a caller can write
    ``mean1=100`` instead of ``p1=100``. Use a list to give a parameter several
    aliases. Passing both the canonical name and an alias, or two aliases of the
    same parameter, raises.

    Examples
    --------
    >>> @alias_params(p2="mean2")
    ... def f(p2):
    ...     return p2
    >>> f(mean2=3)
    3
    """
    alias_to_canonical: dict[str, str] = {}
    for canonical, names in aliases.items():
        for name in [names] if isinstance(names, str) else names:
            alias_to_canonical[name] = canonical

    def decorator(func: Callable) -> Callable:
        params = inspect.signature(func).parameters
        for canonical in aliases:
            if canonical not in params:
                raise TypeError(
                    f"{func.__name__} has no parameter '{canonical}' to alias"
                )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for alias, canonical in alias_to_canonical.items():
                if alias in kwargs:
                    if canonical in kwargs:
                        raise TypeError(
                            f"{func.__name__}() got both '{canonical}' and its alias '{alias}'"
                        )
                    kwargs[canonical] = kwargs.pop(alias)
            return func(*args, **kwargs)

        return wrapper

    return decorator
