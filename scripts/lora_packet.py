import struct, time

CLASS_CODE = {"animal": 1, "fallen_tree": 2}
CODE_NAME = {v: k for k, v in CLASS_CODE.items()}
FMT = ">BBBIB"          # node_id, class, confidence%, timestamp, sequence = 8 bytes

def encode(node_id, cls_name, conf, seq):
    return struct.pack(FMT, node_id, CLASS_CODE.get(cls_name, 9),
                       int(conf * 100), int(time.time()), seq % 256)

def decode(packet):
    node, cls, conf, ts, seq = struct.unpack(FMT, packet)
    return {"node": node, "class": CODE_NAME.get(cls, "unknown"),
            "confidence": conf, "time": time.strftime("%H:%M:%S", time.localtime(ts)),
            "seq": seq}