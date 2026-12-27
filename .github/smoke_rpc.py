"""Serve the escrow reads needed by the hosted entry point and readiness probe."""

import json
import os
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ekido_core.jobkeys import create_job_key
from eth_abi import encode
from eth_account import Account
from eth_utils import keccak

signer = Account.create()
abi = []
answers = {}


def view(name, inputs, output, value):
    signature = f"{name}({','.join(inputs)})"
    selector = "0x" + keccak(text=signature)[:4].hex()
    answers[selector] = "0x" + encode([output], [value]).hex()
    abi.append({
        "type": "function", "name": name, "stateMutability": "view",
        "inputs": [{"name": f"x{i}", "type": t} for i, t in enumerate(inputs)],
        "outputs": [{"name": "", "type": output}],
    })


view("token", [], "address", "0x036CbD53842c5426634e7929541eC2318f3dCF7e")
view("coordinator", [], "address", signer.address)
view("currentVerifierSet", [], "uint32", 1)
view("quorumOf", ["uint32"], "uint256", 2)
view("isVerifier", ["uint32", "address"], "bool", True)


class Rpc(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request["method"] == "eth_call":
            result = answers[request["params"][0]["data"][:10]]
        else:
            result = {
                "eth_chainId": hex(84532),
                "eth_getBlockByNumber": {"timestamp": hex(int(time.time()))},
                "eth_getBalance": hex(10**18),
            }[request["method"]]
        body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = HTTPServer(("127.0.0.1", 0), Rpc)
if os.fork() == 0:
    server.serve_forever()

artifact = Path("/tmp/GPUChainEscrow.json")
artifact.write_text(json.dumps({"abi": abi}))
os.environ.update(
    ESCROW_ARTIFACT=str(artifact),
    ESCROW_ADDRESS=Account.create().address,
    RPC_URL=f"http://127.0.0.1:{server.server_port}",
    COORDINATOR_PRIVATE_KEY=signer.key.hex(),
    VERIFIER_ADDRESSES=",".join(Account.create().address for _ in range(2)),
    API_TOKEN=secrets.token_hex(),
    JOB_KEY_WRAP="local",
    LOCAL_WRAP_IDENTITY=create_job_key().identity,
)
os.execvp(sys.argv[1], sys.argv[1:])
