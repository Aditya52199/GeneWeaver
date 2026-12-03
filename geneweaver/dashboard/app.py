"""Textual scan controls; computation runs off the UI event loop."""
def run_dashboard():
    try:
        from textual.app import App, ComposeResult
        from textual.containers import Horizontal, Vertical
        from textual.widgets import Header, Footer, Static, Input, Select, Button, DataTable
        from textual import work
    except ImportError as exc:
        raise RuntimeError("Dashboard requires optional dependency 'textual'") from exc
    import threading, json
    from pathlib import Path
    from argparse import Namespace

    class GeneWeaverApp(App):
        TITLE="GeneWeaver | HPC Candidate Scanner"
        CSS="""
        Screen { layout: vertical; }
        #form { height: auto; padding: 1 2; border: round $accent; }
        .row { height: 3; }
        Input { width: 1fr; margin-right: 1; }
        Select { width: 1fr; margin-right: 1; }
        Button { margin-right: 1; }
        #status { height: 5; border: round $success; padding: 1; }
        #results { height: 1fr; }
        """
        BINDINGS=[("q","quit","Quit")]
        def __init__(self):
            super().__init__(); self.cancel_event=threading.Event()
        def compose(self) -> ComposeResult:
            yield Header()
            with Vertical(id="form"):
                yield Input(placeholder="FASTA path",id="fasta")
                with Horizontal(classes="row"):
                    yield Input(placeholder="Guide DNA sequence",id="guide")
                    yield Input(value="NGG",placeholder="PAM",id="pam")
                    yield Input(value="4",placeholder="Max mismatches",id="mismatches")
                with Horizontal(classes="row"):
                    yield Select([(name,name) for name in ("cpu","cuda","distributed")],value="cpu",id="engine")
                    yield Input(value="geneweaver_results.csv",placeholder="Output CSV/TSV/JSON",id="output")
                    yield Button("Start scan",variant="success",id="start")
                    yield Button("Cancel",variant="error",id="cancel",disabled=True)
            yield Static("Ready. Candidates are computational predictions, not confirmed mutations.",id="status")
            yield Static("No scan running",id="progress")
            yield Static("Select a candidate to inspect mismatch positions.",id="alignment")
            yield DataTable(id="results")
            yield Footer()
        def on_mount(self):
            table=self.query_one("#results",DataTable)
            for col in ("Record","Start","Strand","Guide","Candidate","Mismatches","Mismatch positions","Score"): table.add_column(col)
        def on_button_pressed(self,event):
            if event.button.id=="start":
                self.cancel_event.clear(); self.query_one("#start",Button).disabled=True; self.query_one("#cancel",Button).disabled=False
                self._scan()
            elif event.button.id=="cancel":
                self.cancel_event.set(); self.query_one("#status",Static).update("Cancellation requested; finishing the active chunk…")
        @work(thread=True,exclusive=True)
        def _scan(self):
            try:
                fasta=Path(self.query_one("#fasta",Input).value.strip())
                guide=self.query_one("#guide",Input).value.strip()
                pam=self.query_one("#pam",Input).value.strip() or "NGG"
                mismatches=int(self.query_one("#mismatches",Input).value)
                engine=self.query_one("#engine",Select).value
                output=Path(self.query_one("#output",Input).value.strip())
                args=Namespace(fasta=fasta,guide=guide,pam=pam,max_mismatches=mismatches,engine=engine,cuda_kernel="baseline",chunk_size=1_000_000,batch_starts=65_536,workers=None,gpu_workers=[],scheduler_address=None,output=output,report=None,progress=False)
                from geneweaver.main import do_scan
                import contextlib,io
                def on_progress(bases,chunks,candidates):
                    self.call_from_thread(self.query_one("#progress",Static).update,f"Processed {bases:,} bases across {chunks} chunks; {candidates} candidates found")
                with contextlib.redirect_stdout(io.StringIO()):
                    report=do_scan(args,self.cancel_event,on_progress)
                self.call_from_thread(self._show_results,report,output)
            except Exception as exc:
                self.call_from_thread(self.query_one("#status",Static).update,f"Scan failed: {type(exc).__name__}: {exc}")
            finally:
                self.call_from_thread(setattr,self.query_one("#start",Button),"disabled",False)
                self.call_from_thread(setattr,self.query_one("#cancel",Button),"disabled",True)
        def _show_results(self,report,path):
            state="Cancelled" if report.get("cancelled") else "Complete"
            self.query_one("#status",Static).update(f"{state}: {report['candidate_count']} candidates | {report['execution_engine']} | {report['elapsed_seconds']:.3f}s | {path}")
            table=self.query_one("#results",DataTable); table.clear()
            if path.exists() and path.suffix.lower() in (".json",".csv",".tsv"):
                if path.suffix.lower()==".json": rows=json.loads(path.read_text(encoding="utf8"))
                else:
                    import csv
                    with path.open(newline="",encoding="utf8") as handle: rows=list(csv.DictReader(handle,delimiter="\t" if path.suffix.lower()==".tsv" else ","))
                for row in rows[:500]: table.add_row(row["chromosome"],str(row["start"]),row["strand"],row["guide"],row["candidate"],str(row["mismatch_count"]),str(row["mismatch_positions"]),str(row["predicted_off_target_score"]))
        def on_data_table_row_selected(self,event):
            from geneweaver.dashboard.widgets import format_alignment_markup
            row=self.query_one("#results",DataTable).get_row(event.row_key)
            raw_positions=str(row[6]); positions=raw_positions.replace(";",",").split(",") if raw_positions else []
            self.query_one("#alignment",Static).update(format_alignment_markup(str(row[3]),str(row[4]),positions))
    GeneWeaverApp().run()
