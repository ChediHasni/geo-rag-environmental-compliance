import psycopg2


# ==========================================
# DATABASE CONNECTION
# ==========================================

conn = psycopg2.connect(
    host="localhost",
    database="georag",
    user="postgres",
    password="1234",
    port="5432"
)


# ==========================================
# FUNCTION:
# Check if GPS coordinate is inside
# a protected area polygon
# ==========================================

def check_protected_area(latitude, longitude):

    cursor = conn.cursor()


    # We create a POINT from the input GPS coordinates
    #
    # ST_MakePoint(longitude, latitude)
    #
    # because GIS convention is:
    # X = longitude
    # Y = latitude
    #
    # Example:
    # Tunisia:
    # longitude = 10.18
    # latitude = 36.8
    #
    # Then we transform it to SRID 4326
    # (WGS84 coordinate system)

    sql = """

    SELECT DISTINCT
        name

    FROM protected_areas

    WHERE ST_Intersects(

        geom,

        ST_SetSRID(
            ST_MakePoint(%s,%s),
            4326
        )

    );

    """


    cursor.execute(
        sql,
        (
            longitude,
            latitude
        )
    )


    result = cursor.fetchall()


    cursor.close()


    return result



# ==========================================
# TEST
# ==========================================


if __name__ == "__main__":

    lat = 37.14937851528356
    lon = 9.65858285570481

    areas = check_protected_area(lat, lon)

    if areas:
        print("Point is inside protected area")

        for area in areas:
            print(area)

    else:
        print("Point is not inside a protected area")