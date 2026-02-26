#!/usr/bin/env python3
import os
import subprocess
import sys


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    proto_dir = os.path.join(root, "proto")
    proto_file = os.path.join(proto_dir, "programl.proto")
    out_dir = proto_dir

    if not os.path.exists(proto_file):
        raise SystemExit(f"Missing proto file: {proto_file}")

    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"-I{proto_dir}",
        f"--python_out={out_dir}",
        proto_file,
    ]
    subprocess.check_call(cmd)
    print("Generated protobuf bindings in proto/")


if __name__ == "__main__":
    main()
