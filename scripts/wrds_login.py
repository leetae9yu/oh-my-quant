"""One-time WRDS login. Run it in your own terminal: approve the Duo push, answer 'y' to create ~/.pgpass."""
import wrds

username = input("WRDS username: ").strip()
db = wrds.Connection(wrds_username=username)
db.create_pgpass_file()
print("OK: connected and ~/.pgpass written")
db.close()
