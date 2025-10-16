from psycopg2.pool import SimpleConnectionPool
import os

# קרא את משתני הסביבה
host = os.getenv("AG_DB_HOST", "localhost")
port = os.getenv("AG_DB_PORT", 5432)
dbname = os.getenv("AG_DB_NAME", "agdetection")
user = os.getenv("AG_DB_USER", "aguser")
password = os.getenv("AG_DB_PASSWORD", "agpassword")

# צור pool עם מינימום ומקסימום חיבורים
try:
    pool = SimpleConnectionPool(
        1, 5,  # מינימום 1, מקסימום 5 חיבורים
        host=host,
        port=port,
        dbname=dbname,
        user=user,
        password=password
    )
    if pool:
        print("Connection pool created successfully!")
    
    # קח חיבור מה-pool
    conn = pool.getconn()
    print("Got a connection from the pool!")

    # סגור את החיבור והחזר ל-pool
    pool.putconn(conn)

except Exception as e:
    print(f"Failed to create pool or connect: {e}")

import os
from dotenv import load_dotenv

print("=== Testing environment variables ===")
load_dotenv()

password = os.getenv("AG_DB_PASSWORD")
print(f"AG_DB_PASSWORD from env: '{password}'")
print(f"Type: {type(password)}")
print(f"Is None: {password is None}")
print(f"Is empty string: {password == ''}")
print(f"Length: {len(password) if password else 0}")

# Test with default
password_with_default = os.getenv("AG_DB_PASSWORD") or "agpassword"
print(f"With 'or' operator: '{password_with_default}'")