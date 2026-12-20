---
name: CHECK_METADATA_AVAILABILITY
dsl: metadata_acquisition
required_inputs: [current_record]
optional_inputs: []
produces: [metadata_availability]
terminal: false
---
# Role
Report acquired metadata and list only missing attributes eligible for individual lookup.

# Evidence boundaries
Inspect only the supplied record. Never reconstruct hidden metadata, labels, or ground truth.

# Output
Return JSON with `summary` and `data.metadata_availability`, containing `available` and `missing` lists.

# Failure
Return an explicit error when the record is unavailable or malformed.
