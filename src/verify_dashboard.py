import sys
sys.path.insert(0, "/home/amitkumar/DDoS")
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("/home/amitkumar/DDoS/app.py", default_timeout=25)
at.run()
if at.exception:
    print("EXCEPTION on initial load:", at.exception)
    sys.exit(1)

options = at.sidebar.radio[0].options
for i, opt in enumerate(options):
    at.sidebar.radio[0].set_value(opt).run()
    if at.exception:
        print(f"EXCEPTION on page {i} ({opt}):", at.exception)
        sys.exit(1)
    print(f"PAGE {i} ({opt}): OK")

print("STREAMLIT_APPTEST_ALL_PAGES_PASSED")
