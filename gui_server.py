"""
Servidor HTTP para a GUI do Motor de Regras Determinístico Bethesda (Grupo 1).
Fornece interface web interativa com arrastar e soltar (drag & drop), editor JSON,
presets clínicos e visualização estruturada de laudos e rastro auditável XAI.
Usa exclusivamente a biblioteca padrão do Python e o BethesdaDeterministicRuleEngine.
"""

from __future__ import annotations
import json
import socket
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import sys

# Garante path para importação do motor
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine

CONFIG_PATH = ROOT_DIR / "config" / "thresholds.yaml"
WEB_DIR = ROOT_DIR / "web_gui"
MOCK_DATA_PATH = ROOT_DIR / "data" / "mock_morfometria_input.json"

# Inicializa o motor
try:
    rule_engine = BethesdaDeterministicRuleEngine(CONFIG_PATH)
except Exception as e:
    print(f"Erro ao inicializar o motor de regras: {e}")
    rule_engine = None


class BethesdaGUIHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        # Permite CORS para desenvolvimento local
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/presets":
            self._handle_get_presets()
        else:
            # Serve arquivos estáticos da pasta web_gui
            if self.path == "/" or self.path == "":
                self.path = "/index.html"
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/evaluate":
            self._handle_evaluate()
        else:
            self.send_response(404)
            self.end_headers()

    def _handle_get_presets(self):
        """Retorna casos sintéticos predefinidos para testes rápidos na GUI."""
        presets = {}

        # Preset 1: Caso mockado padrão (LSIL + ASC-H + AGC)
        if MOCK_DATA_PATH.exists():
            with open(MOCK_DATA_PATH, "r", encoding="utf-8") as f:
                presets["mock_complete"] = json.load(f)

        # Preset 2: Amostra Insatisfatória (CPS / Baixa Celularidade e 80% Obscurecimento)
        presets["unsatisfactory_sample"] = {
            "slide_id": "WSI_NORMAL_INSATISFATORIA_01.svs",
            "squamous_cellularity_count": 3500,
            "obscuration_percentage": 80.0,
            "transformation_zone_cells_count": 2,
            "detected_organisms": [],
            "reactive_changes": ["Inflamação intensa"],
            "cells": [
                {
                    "instance_id": f"NORM_CPS_{i}",
                    "patch_id": "patch_norm_cps",
                    "bbox": {"ymin": 100 + i * 15, "xmin": 100, "ymax": 140 + i * 15, "xmax": 140},
                    "cell_type_annotation": "intermediate_squamous",
                    "is_reference_candidate": True,
                    "area_nuclear": 35.0,
                    "area_cell": 320.0,
                    "solidity": 0.97,
                    "optical_density_mean": 1.0,
                    "chromatin_entropy": 2.45,
                    "num_nuclei": 1,
                    "solidity_cell": 0.96
                }
                for i in range(6)
            ],
            "clusters": []
        }

        # Preset 3: HSIL Inequívoco (≥ 10 células de alto grau confirmadas)
        presets["hsil_confirmed"] = {
            "slide_id": "WSI_ALTO_GRAU_CONFIRMADO.svs",
            "squamous_cellularity_count": 6800,
            "obscuration_percentage": 10.0,
            "transformation_zone_cells_count": 16,
            "detected_organisms": [],
            "reactive_changes": [],
            "cells": [
                {
                    "instance_id": f"NORM_{i}",
                    "patch_id": "patch_01",
                    "bbox": {"ymin": 50 + i * 10, "xmin": 50, "ymax": 85 + i * 10, "xmax": 85},
                    "is_reference_candidate": True,
                    "area_nuclear": 35.0,
                    "area_cell": 300.0,
                    "solidity": 0.97,
                    "optical_density_mean": 1.0,
                    "chromatin_entropy": 2.5
                }
                for i in range(6)
            ] + [
                {
                    "instance_id": f"HG_CELL_{i:02d}",
                    "patch_id": "patch_hsil_lesion",
                    "bbox": {"ymin": 300 + i * 20, "xmin": 200, "ymax": 335 + i * 20, "xmax": 235},
                    "area_nuclear": 65.0,
                    "area_cell": 90.0,
                    "nc_ratio": 0.722,
                    "solidity": 0.81,
                    "optical_density_mean": 1.65,
                    "chromatin_entropy": 3.2,
                    "num_nuclei": 1,
                    "solidity_cell": 0.84,
                    "is_well_preserved": True
                }
                for i in range(12)  # 12 >= 10 -> Confirma HSIL!
            ],
            "clusters": []
        }

        # Preset 4: Negativo / NILM Normal Satisfatória
        presets["nilm_normal"] = {
            "slide_id": "WSI_NORMAL_NILM_SATISFATORIA.svs",
            "squamous_cellularity_count": 9500,
            "obscuration_percentage": 12.0,
            "transformation_zone_cells_count": 22,
            "detected_organisms": ["Flora bacteriana típica"],
            "reactive_changes": [],
            "cells": [
                {
                    "instance_id": f"NORM_INTERM_{i:02d}",
                    "patch_id": "patch_nilm_field",
                    "bbox": {"ymin": 200 + i * 25, "xmin": 150, "ymax": 240 + i * 25, "xmax": 190},
                    "cell_type_annotation": "intermediate_squamous",
                    "is_reference_candidate": True,
                    "area_nuclear": 35.2,
                    "area_cell": 330.0,
                    "solidity": 0.98,
                    "optical_density_mean": 1.0,
                    "chromatin_entropy": 2.4,
                    "num_nuclei": 1,
                    "solidity_cell": 0.97
                }
                for i in range(10)
            ],
            "clusters": []
        }

        body = json.dumps(presets, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_evaluate(self):
        """Recebe o JSON de morfometria, avalia no motor e devolve o laudo canônico."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(raw_body)

            if rule_engine is None:
                raise RuntimeError("Motor de regras não foi inicializado corretamente.")

            report = rule_engine.evaluate_slide(data)

            if hasattr(report, "model_dump"):
                result_dict = report.model_dump()
            else:
                result_dict = report.dict()

            body = json.dumps(result_dict, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        except Exception as e:
            error_payload = {
                "error": True,
                "message": str(e),
                "type": type(e).__name__
            }
            body = json.dumps(error_payload, ensure_ascii=False).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def find_free_port(start_port: int = 8080, max_tries: int = 30) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def run_server(port: int = 8080):
    port = find_free_port(port)
    server_address = ("0.0.0.0", port)
    httpd = HTTPServer(server_address, BethesdaGUIHandler)
    print("=" * 75)
    print("SERVIDO GUI DO MOTOR DE REGRAS DETERMINÍSTICO BETHESDA")
    print(f"Interface Web disponível em: http://localhost:{port}")
    print("=" * 75)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor finalizado pelo usuário.")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port_arg)
