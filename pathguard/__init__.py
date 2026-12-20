"""PathGuard: pedestrian-first road conflict detection.

A walker's position is matched to the traffic camera watching them, the
vehicles that camera sees are measured in metres and metres per second, and
the risk to the walker is reduced to one number: seconds until a vehicle
reaches them. That number drives the alert on the walker's own phone.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
