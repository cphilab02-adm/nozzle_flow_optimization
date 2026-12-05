import os
s = open("page/index.html", encoding="utf-8").read()
names = ["data.json", "nozzle.json", "nozzle_fields.json", "family.json", "family2.json", "search.json"]
parts = ",\n".join(f'"{n}": ' + open("page/" + n, encoding="utf-8").read().replace("</", "<\/") for n in names)
inj = "<script>\nconst __DATA = {" + parts + "};\nconst __fetch = window.fetch;\nwindow.fetch = u => (u in __DATA) ? Promise.resolve({ ok: true, json: () => Promise.resolve(__DATA[u]) }) : __fetch(u);\n</script>\n"
a = '<link rel="stylesheet" href="https://cdnjs'
assert s.count(a) == 1
s = s.replace(a, inj + a)
open("nozzle_optimization_standalone.html", "w", encoding="utf-8", newline="\n").write(s)
print(os.path.getsize("nozzle_optimization_standalone.html") / 1e6, "MB")
