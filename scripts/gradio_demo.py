"""Gradio demo for German legal metadata extraction.

Usage:
    uv run python -m scripts.gradio_demo

    # With specific model
    uv run python -m scripts.gradio_demo --model Qwen/Qwen3-8B

    # With LoRA weights
    uv run python -m scripts.gradio_demo --model Qwen/Qwen3-8B --lora-path artifacts/runs/qwen3_8b/lora_weights
"""

from run import setup_env

setup_env()

import argparse
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Real sample from the OpenLegalData validation set (harshildarji/openlegaldata).
# This is the same data the evaluator uses, so the demo exercises the
# identical input distribution.
SAMPLE_TEXT = """\
Die Beschwerde der Antragstellerin gegen die Feststellung der Unzulässigkeit \
des Verwaltungsrechtswegs und die Verweisung des Rechtsstreits an das \
Amtsgericht Recklinghausen durch den Beschluss des Verwaltungsgerichts \
Gelsenkirchen vom 29.8.2022 wird verworfen. Die Antragstellerin trägt die \
Kosten des Beschwerdeverfahrens. Von der Erhebung von Gerichtskosten wird \
abgesehen. Die Beschwerde an das Bundesverwaltungsgericht wird nicht zugelassen.

Die Beschwerde der Antragstellerin gegen den Beschluss des \
Verwaltungsgerichts Gelsenkirchen vom 29.8.2022 ist unzulässig. Die \
Antragstellerin ist entgegen § 147 Abs. 1 Satz 2 i. V. m. § 67 Abs. 4 und \
Abs. 2 VwGO nicht durch einen hierfür zugelassenen Prozessbevollmächtigten \
vertreten. Das Vertretungserfordernis gilt bereits für die Einlegung der \
Beschwerde (vgl. § 67 Abs. 4 Satz 2 VwGO). Darauf ist die Antragstellerin \
in der Rechtsmittelbelehrung des angefochtenen Beschlusses sowie in den von \
ihr geführten Verfahren 4 E 385/22, 4 E 480/22 und 4 E 541/22 kürzlich \
bereits mehrfach hingewiesen worden. Auch als (ehemalige) ehrenamtliche \
Richterin unterliegt sie dem Vertretungszwang nach § 67 Abs. 4 Satz 1 VwGO. \
Hierauf ist die Antragstellerin ebenfalls in den vorgenannten Verfahren \
bereits hingewiesen worden. Aus § 67 Abs. 5 VwGO ergibt sich nichts anderes. \
Da die Antragstellerin dennoch erneut erklärt hat, sich in diesem Verfahren \
selbst vertreten zu können und zu wollen (Seite 5 des \
Beschwerdeschriftsatzes vom 5.9.2022), ist sowohl auf einen erneuten Hinweis \
auf das Vertretungserfordernis verzichtet als auch von einer Auslegung des \
Begehrens als Antrag auf Bewilligung von Prozesskostenhilfe für eine durch \
einen Prozessbevollmächtigten noch einzulegende Beschwerde abgesehen worden. \
Da nach dem Akteninhalt eine Befassung der zuständigen Gerichtsbarkeit mit \
der Angelegenheit dringlich erscheint, ist der Ablauf der Beschwerdefrist \
nicht abgewartet worden. Die Kostenentscheidung folgt aus § 154 Abs. 2 VwGO. \
Die etwaige mangelnde Prozessfähigkeit der Antragstellerin hindert nicht \
daran, die Kostenfolge der vorgenannten Regelung auszusprechen. Vgl. BVerwG, \
Beschluss vom 2.4.1998 – 3 B 70.97 –, juris, Rn. 2, und BGH, Beschluss \
vom 4.3.1993 – V ZB 5/93 –, BGHZ 121, 397 = juris, Rn. 10, jeweils \
m. w. N. Die Entscheidung über die Nichterhebung von Gerichtskosten beruht \
auf § 21 Abs. 1 Satz 3 GKG. Die Beschwerde an das Bundesverwaltungsgericht \
ist nicht zuzulassen, weil die Voraussetzungen des § 17a Abs. 4 Satz 5 GVG \
nicht vorliegen. Dieser Beschluss ist nach § 152 Abs. 1 VwGO, § 173 Satz 1 \
VwGO i. V. m. § 17a Abs. 4 Satz 4 GVG unanfechtbar."""


def create_demo(engine):
    """Create the Gradio demo interface."""
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio is required for the demo. Install with: pip install gradio")

    def extract_metadata(text: str) -> str:
        """Extract metadata from court decision text."""
        if not text.strip():
            return "Bitte geben Sie einen Text ein."

        try:
            result = engine.generate(text)

            # Format output nicely
            output = {
                "decision_type": result.get("decision_type", "nicht erkannt"),
                "jurisdiction": result.get("jurisdiction", "nicht erkannt"),
                "law_references": result.get("law_references", []),
                "case_references": result.get("case_references", []),
            }

            formatted = json.dumps(output, ensure_ascii=False, indent=2)

            if not result.get("parse_success", False):
                formatted += "\n\nWarnung: Die Ausgabe konnte nicht vollständig geparst werden."
                formatted += f"\n\nRohe Modellausgabe:\n{result.get('raw_output', 'k.A.')[:500]}"

            return formatted
        except Exception as e:
            logger.exception("Error during extraction")
            return f"Fehler bei der Extraktion: {e}"

    # Create interface
    with gr.Blocks(title="Metadatenextraktion aus Gerichtsentscheidungen", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
        # Metadatenextraktion aus Gerichtsentscheidungen

        Diese Demo extrahiert strukturierte Metadaten aus deutschen Gerichtsentscheidungen mittels eines LLM nach LoRA-Finetuning.

        **Extrahierte Felder:**
        - **Entscheidungsart**: Urteil, Beschluss, etc.
        - **Rechtsgebiet**: Zivilrecht, Strafrecht, etc.
        - **Gesetzesreferenzen**: Referenzen auf Paragraphen
        - **Aktenzeichen**: Verweise auf Gerichtsentscheidungen
        """
        )

        with gr.Row():
            with gr.Column(scale=2):
                input_text = gr.Textbox(
                    label="Gerichtsentscheidung eingeben",
                    placeholder="Fügen Sie hier den Text einer Gerichtsentscheidung ein...",
                    lines=20,
                    value=SAMPLE_TEXT,
                )
                submit_btn = gr.Button("Metadaten extrahieren", variant="primary")

            with gr.Column(scale=1):
                output_text = gr.Textbox(label="Extrahierte Metadaten (JSON)", lines=20, interactive=False)

        # Connect button
        submit_btn.click(fn=extract_metadata, inputs=[input_text], outputs=[output_text])

        gr.Markdown(
            """
        ---
        **Hinweis:** Dies ist ein Demonstrator des MWL-Projekts (More-With-Less) zum
        Finetuning von LLMs mit reduziertem Trainingsaufwand.
        """
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio demo for legal metadata extraction")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="Model name or path")
    parser.add_argument("--lora-path", type=str, default=None, help="Path to LoRA weights")
    parser.add_argument("--use-vllm", action="store_true", help="Use vLLM for inference (faster)")
    parser.add_argument("--port", type=int, default=7860, help="Port for Gradio server")
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument(
        "--server-name",
        type=str,
        default="127.0.0.1",
        help="Server hostname (use 0.0.0.0 for LAN access)",
    )
    args = parser.parse_args()

    # Initialize engine
    from mwl.data.openlegaldata import LEGAL_SYSTEM_PROMPT
    from mwl.inference.vllm_engine import HFInferenceEngine, InferenceConfig, VLLMInferenceEngine

    config = InferenceConfig(
        model_name_or_path=args.model,
        lora_weights_path=args.lora_path,
    )

    if args.use_vllm:
        logger.info("Using vLLM inference engine")
        engine = VLLMInferenceEngine(config, system_prompt=LEGAL_SYSTEM_PROMPT)
    else:
        logger.info("Using HuggingFace inference engine")
        engine = HFInferenceEngine(config, system_prompt=LEGAL_SYSTEM_PROMPT)

    # Pre-load model
    logger.info("Loading model...")
    engine.load()
    logger.info("Model loaded!")

    # Create and launch demo
    demo = create_demo(engine)
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
