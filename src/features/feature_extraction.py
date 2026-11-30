
"""
Feature extraction utilities for AWS CloudTrail.

Converts raw CloudTrail event records into structured
machine learning features.
"""

import numpy as np
import pandas as pd


def extract_features(record: dict) -> dict:
    """
    Extract structured features from one CloudTrail event.

    Feature groups:
    - Event information
    - Identity information
    - Resource information
    - Request and response information
    - Client and network information
    - Event outcome
    - Temporal information
    """

    # Identity information
    identity = record.get("userIdentity") or {}

    if not isinstance(identity, dict):
        identity = {}

    session_context = identity.get("sessionContext") or {}

    if not isinstance(session_context, dict):
        session_context = {}

    session_issuer = session_context.get("sessionIssuer") or {}

    if not isinstance(session_issuer, dict):
        session_issuer = {}

    # Resource information
    resources = record.get("resources") or []

    if not isinstance(resources, list):
        resources = []

    # Request parameters
    request_params = record.get("requestParameters") or {}

    if not isinstance(request_params, dict):
        request_params = {}

    # Response elements
    response_elements = record.get("responseElements") or {}

    if not isinstance(response_elements, dict):
        response_elements = {}

    # TLS information
    tls_details = record.get("tlsDetails") or {}

    if not isinstance(tls_details, dict):
        tls_details = {}

    # Convert event timestamp
    event_time = pd.to_datetime(
        record.get("eventTime"),
        errors="coerce",
        utc=True
    )

    # Extract resource types
    resource_types = [
        str(resource.get("type"))
        for resource in resources
        if (
            isinstance(resource, dict)
            and resource.get("type") is not None
        )
    ]

    source_ip = record.get("sourceIPAddress")

    features = {

        # Event features
        "event_source": record.get("eventSource"),
        "event_name": record.get("eventName"),
        "event_type": record.get("eventType"),
        "event_category": record.get("eventCategory"),
        "aws_region": record.get("awsRegion"),
        "read_only": record.get("readOnly"),
        "management_event": record.get("managementEvent"),

        # Identity features
        "identity_type": identity.get("type"),
        "session_issuer_type": session_issuer.get("type"),

        # Resource features
        "resource_count": len(resources),
        "resource_types": " ".join(resource_types),

        # Request features
        "request_parameter_keys": " ".join(
            sorted(map(str, request_params.keys()))
        ),

        "response_element_keys": " ".join(
            sorted(map(str, response_elements.keys()))
        ),

        # Client and network features
        "source_ip": source_ip,
        "user_agent": record.get("userAgent"),
        "tls_version": tls_details.get("tlsVersion"),
        "client_host": tls_details.get(
            "clientProvidedHostHeader"
        ),

        # Event outcome
        "error_code": record.get("errorCode"),

        "error_message_present": int(
            bool(record.get("errorMessage"))
        ),

        # Temporal features
        "event_hour": (
            event_time.hour
            if pd.notna(event_time)
            else np.nan
        ),

        "event_weekday": (
            event_time.dayofweek
            if pd.notna(event_time)
            else np.nan
        ),

        "event_month": (
            event_time.month
            if pd.notna(event_time)
            else np.nan
        ),
    }

    return features


def create_feature_dataframe(
    records: list,
    split_name: str
) -> pd.DataFrame:
    """
    Convert CloudTrail records into a feature DataFrame.

    Adds:
    - Extracted features
    - Binary attack labels
    - Original attack scenario names
    - Dataset split identification
    """

    rows = []

    for record in records:

        features = extract_features(record)

        attack_name = record.get("attack_name")

        features["label"] = int(
            attack_name is not None
        )

        features["attack_name"] = attack_name
        features["split"] = split_name

        rows.append(features)

    return pd.DataFrame(rows)
