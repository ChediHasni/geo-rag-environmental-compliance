from scripts.postgis.spatial_function import check_protected_area


def protected_area_check(latitude, longitude):
    """
    Check if a GPS coordinate is inside a protected area.
    """

    result = check_protected_area(
        latitude,
        longitude
    )

    if result:
        return {
            "inside_protected_area": True,
            "areas": [r[0] for r in result]
        }

    return {
        "inside_protected_area": False,
        "areas": []
    }