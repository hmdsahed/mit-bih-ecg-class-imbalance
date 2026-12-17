"""Re-implementations of published DS1->DS2 heartbeat classifiers (notebook 24).

Each module builds the method's own features from the raw MIT-BIH files and
returns one row per annotated beat, keyed by (record, annotation sample), so
every method can be scored on exactly the same DS2 beats as our own models.
"""
