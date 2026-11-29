from onnx import defs

names = sorted({s.name for s in defs.get_all_schemas()})
print('\n'.join(names))
