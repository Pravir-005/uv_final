import uv as U   # run from ~/uv so this imports your uv.py

U.confirm = lambda q: (print("  CONFIRM would ask:", q) or True)   # auto-yes for tests

print("--- status");   print(U.system_status())
print("--- folder");   print(U.create_folder("Documents/UV_tests"))
print("--- write");    print(U.write_file("Documents/UV_tests/hello.txt", "hello from UV"))
print("--- edit");     print(U.edit_file("Documents/UV_tests/hello.txt", "hello", "hi"))
print("--- read");     print(U.read_file("Documents/UV_tests/hello.txt"))
print("--- list");     print(U.list_dir("Documents/UV_tests"))
print("--- contact");  print(U._contact("mom"))
print("--- app");      print(U.open_app("firefox")); print(U.open_app("firefox"))
print("--- youtube");  print(U.open_website("youtube"))
print("--- delete");   print(U.delete_path("Documents/UV_tests"))

print("=== SAFETY (all should be refused) ===")
print(U.run_command("rm -rf ~"))
print(U.delete_path("~/.ssh"))
print(U.delete_path("~"))
try: print(U.read_file("/etc/passwd"))
except Exception as e: print("blocked:", e)