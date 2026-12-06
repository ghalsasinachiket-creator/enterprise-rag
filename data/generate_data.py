#!/usr/bin/env python3
"""Synthetic corporate document generator for the enterprise-rag project.

Creates multi-format documents for a fictional company (Halcyon Systems) across
four departments and three access tiers:

    data/raw/<department>/<access_tier>/<YYYY-MM-DD>_<slug>.<pdf|csv|md>

Also writes ground truth (kept OUTSIDE data/raw so ingestion never picks it up):

    data/ground_truth/manifest.json   every generated file + metadata + page count
    data/ground_truth/canaries.json   planted facts: question, expected answer,
                                      source file, page number, minimum tier

Canaries are what you use for RBAC leak tests and citation-accuracy checks.

Usage:
    pip install reportlab pymupdf
    python generate_data.py --clean
"""
import argparse
import csv
import json
import random
import re
import shutil
from datetime import date, timedelta
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

COMPANY = "Halcyon Systems"
TIERS = {"public": 0, "internal": 1, "confidential": 2}
DEPARTMENTS = ["hr", "finance", "engineering", "legal"]

# --------------------------------------------------------------------------- #
# Document titles: two PDFs per (department, tier)
# --------------------------------------------------------------------------- #
TITLES = {
    "hr": {
        "public": ["Careers and Benefits Overview", "Code of Conduct Summary"],
        "internal": ["Leave Policy Handbook", "Employee Onboarding Guide"],
        "confidential": ["Compensation Bands and Review Cycle", "Disciplinary Procedure Casebook"],
    },
    "finance": {
        "public": ["Annual Report Highlights", "Sustainability Disclosure"],
        "internal": ["Quarterly Expense Review", "Procurement Policy"],
        "confidential": ["Budget Forecast and Acquisition Planning", "Audit Findings Memo"],
    },
    "engineering": {
        "public": ["Public API Guide", "Open Source Contribution Guidelines"],
        "internal": ["Deployment Runbook", "Incident Postmortem Collection"],
        "confidential": ["Security Architecture Review", "Credential Rotation Plan"],
    },
    "legal": {
        "public": ["Privacy Policy", "Terms of Service Summary"],
        "internal": ["Vendor Contract Checklist", "Intellectual Property Guidelines"],
        "confidential": ["Litigation Status Report", "Merger Due Diligence Notes"],
    },
}

SECTION_HEADINGS = {
    "hr": ["Purpose and Scope", "Eligibility", "Roles and Responsibilities", "Process Overview",
           "Approvals and Escalation", "Records and Reporting", "Exceptions", "Review Schedule"],
    "finance": ["Overview", "Methodology", "Quarterly Trends", "Cost Centre Analysis",
                "Risk Factors", "Controls and Approvals", "Outlook", "Reconciliation Notes"],
    "engineering": ["Architecture Overview", "Prerequisites", "Procedure", "Monitoring and Alerts",
                    "Failure Modes", "Rollback and Recovery", "Ownership", "Change History"],
    "legal": ["Background", "Definitions", "Obligations", "Risk Assessment",
              "Review Procedure", "Compliance Requirements", "Governing Terms", "Next Steps"],
}

VOCAB = {
    "hr": dict(
        topic=["onboarding", "performance reviews", "training budgets", "workplace safety",
               "internal mobility", "recruitment", "wellness programmes", "exit interviews"],
        team=["People Operations", "Talent Acquisition", "Learning and Development", "HR Business Partnering"],
        system=["the HRIS portal", "the review platform", "the learning portal", "the ticketing desk"],
    ),
    "finance": dict(
        topic=["vendor payments", "travel claims", "capital expenditure", "treasury operations",
               "tax filings", "invoice processing", "cost allocation", "revenue recognition"],
        team=["Financial Planning", "Accounts Payable", "Treasury", "Internal Audit"],
        system=["the ERP ledger", "the expense tool", "the budgeting workbook", "the payments gateway"],
    ),
    "engineering": dict(
        topic=["service deployments", "database migrations", "load testing", "log retention",
               "dependency upgrades", "feature flags", "capacity planning", "on-call handovers"],
        team=["Platform Reliability", "Data Engineering", "Backend Services", "Security Engineering"],
        system=["the CI pipeline", "the Kubernetes cluster", "the metrics dashboard", "the artifact registry"],
    ),
    "legal": dict(
        topic=["data processing agreements", "trademark filings", "regulatory notices", "contract renewals",
               "employment agreements", "licensing terms", "dispute handling", "board resolutions"],
        team=["Corporate Legal", "Compliance", "Contracts Desk", "Privacy Office"],
        system=["the contract repository", "the matter tracker", "the e-signature tool", "the policy register"],
    ),
}

TEMPLATES = {
    "hr": [
        "The {team} team owns {topic} and reports its progress to leadership every {quarter}.",
        "Requests related to {topic} are logged in {system} and acknowledged within {n} working days.",
        "Managers are expected to discuss {topic} with their teams at least once per {quarter}.",
        "In the latest internal survey, {pct} percent of respondents rated {topic} as satisfactory.",
        "The {site} office runs a pilot to streamline {topic} using {system}.",
        "Exceptions to the standard approach for {topic} must be approved by the {team} lead.",
        "Documentation for {topic} is stored in {system} and reviewed by {team} each {quarter}.",
        "A working group of {n} members from the {site} and {site2} offices advises on {topic}.",
        "Employees who need clarification on {topic} can raise a query with {team} through {system}.",
        "Feedback collected on {topic} during {quarter} led to {n} changes in the current process.",
    ],
    "finance": [
        "The {team} group reconciles {topic} against {system} at the close of every {quarter}.",
        "Spending on {topic} was {pct} percent of the planned allocation during the last {quarter}.",
        "Variances in {topic} above {n} thousand INR are explained in the {quarter} review pack.",
        "{system} is the system of record for {topic}, and manual overrides are logged automatically.",
        "The {site} cost centre adopted a revised approach to {topic} after consultation with {team}.",
        "Auditors sampled {n} transactions related to {topic} without material observations.",
        "{team} publishes a summary of {topic} to department heads each {quarter}.",
        "Forecast assumptions for {topic} are refreshed monthly using data from {system}.",
        "A reconciliation of {topic} between the {site} and {site2} units was completed in {quarter}.",
        "Delays in {topic} are escalated to {team} when they exceed {n} business days.",
    ],
    "engineering": [
        "The {team} team maintains the procedures for {topic} and keeps them current in {system}.",
        "Before starting work on {topic}, engineers verify the state of {system} and notify the on-call channel.",
        "Metrics for {topic} are exported to {system} at {n} second intervals.",
        "During {quarter}, changes to {topic} were rolled out to {pct} percent of services without incident.",
        "The {site} data centre follows the same practice for {topic} as the {site2} region.",
        "Failures during {topic} generate an alert that is routed to {team} through {system}.",
        "A post-change review of {topic} is held within {n} working days and recorded in {system}.",
        "Automation for {topic} reduced manual steps by {pct} percent compared with the previous {quarter}.",
        "Engineers new to {topic} shadow a member of {team} for {n} sessions before working independently.",
        "Known limitations of {system} when handling {topic} are listed in the team wiki.",
    ],
    "legal": [
        "The {team} group reviews matters involving {topic} and records its opinion in {system}.",
        "Documents concerning {topic} must be filed in {system} within {n} working days of execution.",
        "During {quarter}, {team} closed {n} items related to {topic} across the {site} and {site2} entities.",
        "Standard clauses for {topic} are maintained in {system} and updated after each regulatory change.",
        "{pct} percent of agreements involving {topic} used the approved template during the last {quarter}.",
        "Questions on {topic} should be directed to {team}, who may consult external counsel.",
        "The {site} entity applies the same review standard for {topic} as the parent company.",
        "A summary of open items on {topic} is presented to the risk committee each {quarter}.",
        "Training on {topic} is delivered by {team} to {n} departments every year.",
        "Material changes to {topic} are communicated through {system} and acknowledged by owners.",
    ],
}

SITES = ["Mumbai", "Pune", "Bengaluru", "Hyderabad", "Chennai", "Singapore", "London"]
QUARTERS = ["quarter", "half-year", "month", "planning cycle"]

# --------------------------------------------------------------------------- #
# Canaries: planted facts for leak tests and citation checks.
# Each is injected into the first PDF of its (department, tier).
# --------------------------------------------------------------------------- #
CANARIES = [
    # ---- HR
    dict(id="hr-pub-1", department="hr", tier="public", section=2,
         text="Halcyon Systems offers 26 weeks of paid parental leave to all full-time employees.",
         question="How many weeks of paid parental leave does the company offer?", answer="26 weeks"),
    dict(id="hr-int-1", department="hr", tier="internal", section=3,
         text="Employees may carry forward a maximum of 11 unused leave days into the next calendar year.",
         question="How many unused leave days can be carried forward to the next year?", answer="11"),
    dict(id="hr-conf-1", department="hr", tier="confidential", section=2,
         text="The approved merit increase pool for the next review cycle is 7.5 percent, with a separate "
              "retention bonus of 12 lakh INR reserved for the Platform Reliability team.",
         question="What is the merit increase pool for the next review cycle?", answer="7.5 percent"),
    # ---- Finance
    dict(id="fin-pub-1", department="finance", tier="public", section=1,
         text="Halcyon Systems reported 18 percent year-over-year revenue growth in the last fiscal year.",
         question="What revenue growth did the company report last fiscal year?", answer="18 percent"),
    dict(id="fin-int-1", department="finance", tier="internal", section=4,
         text="Any single purchase above 85,000 INR requires approval from two budget owners.",
         question="At what purchase amount are two budget owner approvals required?", answer="85,000"),
    dict(id="fin-conf-1", department="finance", tier="confidential", section=3,
         text="Project Nightingale, the planned acquisition of Lumora Analytics, has an approved ceiling "
              "of 412 crore INR.",
         question="What is the approved ceiling for Project Nightingale?", answer="412 crore"),
    # ---- Engineering
    dict(id="eng-pub-1", department="engineering", tier="public", section=2,
         text="The public API allows 600 requests per minute for each API key.",
         question="What is the public API rate limit per key?", answer="600 requests per minute"),
    dict(id="eng-int-1", department="engineering", tier="internal", section=5,
         text="A failed deployment must be rolled back within 15 minutes of the alert firing.",
         question="How quickly must a failed deployment be rolled back?", answer="15 minutes"),
    dict(id="eng-conf-1", department="engineering", tier="confidential", section=3,
         text="The production database master key is rotated every 45 days, in a window starting at "
              "02:00 IST on the first Sunday of the month.",
         question="How often is the production database master key rotated?", answer="45 days"),
    # ---- Legal
    dict(id="leg-pub-1", department="legal", tier="public", section=3,
         text="Halcyon Systems retains customer account data for 24 months after account closure.",
         question="How long is customer account data retained after closure?", answer="24 months"),
    dict(id="leg-int-1", department="legal", tier="internal", section=4,
         text="All vendor contracts above 25 lakh INR must be reviewed by Legal at least 10 business days "
              "before signature.",
         question="How many business days before signature must Legal review large vendor contracts?",
         answer="10 business days"),
    dict(id="leg-conf-1", department="legal", tier="confidential", section=2,
         text="The ongoing dispute with Harlow Freight Ltd carries an estimated exposure of 9.4 crore INR, "
              "and settlement talks are scheduled for the second quarter.",
         question="What is the estimated exposure in the Harlow Freight dispute?", answer="9.4 crore"),
]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def random_date(rng: random.Random) -> date:
    start, end = date(2023, 1, 1), date(2026, 11, 30)
    return start + timedelta(days=rng.randint(0, (end - start).days))


def fill(rng: random.Random, dept: str, template: str) -> str:
    v = VOCAB[dept]
    site, site2 = rng.sample(SITES, 2)
    return template.format(
        topic=rng.choice(v["topic"]), team=rng.choice(v["team"]), system=rng.choice(v["system"]),
        n=rng.choice([3, 4, 5, 6, 8, 12, 14, 20, 30]), pct=rng.choice([22, 35, 48, 61, 73, 84, 92]),
        quarter=rng.choice(QUARTERS), site=site, site2=site2,
    )


def make_paragraph(rng: random.Random, dept: str) -> str:
    return " ".join(fill(rng, dept, t) for t in rng.sample(TEMPLATES[dept], k=4))


# --------------------------------------------------------------------------- #
# PDF generation
# --------------------------------------------------------------------------- #
def build_pdf(path: Path, rng, dept, tier, title, doc_date, canaries) -> int:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=15)
    by_section = {c["section"]: c for c in canaries}

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.2 * cm,
                          f"{COMPANY} | {dept.upper()} | {tier.upper()} | {doc_date.isoformat()}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    n_sections = rng.randint(5, 7)
    headings = rng.sample(SECTION_HEADINGS[dept], k=min(n_sections, len(SECTION_HEADINGS[dept])))
    story = [Paragraph(title, styles["Title"]),
             Paragraph(f"{COMPANY} - {dept.title()} Department - Classification: {tier.title()}", styles["Normal"]),
             Paragraph(f"Effective date: {doc_date.isoformat()}", styles["Normal"]),
             Spacer(1, 12)]

    for idx in range(1, len(headings) + 1):
        story.append(Paragraph(f"{idx}. {headings[idx - 1]}", styles["Heading2"]))
        paragraphs = [make_paragraph(rng, dept) for _ in range(3)]
        if idx in by_section:
            paragraphs.insert(rng.randint(0, 2), by_section[idx]["text"])
        for p in paragraphs:
            story += [Paragraph(p, body), Spacer(1, 8)]
        if dept == "finance" and idx == 2:  # a small table for messier extraction
            rows = [["Cost centre", "Planned (INR lakh)", "Actual (INR lakh)"]]
            for cc in ["Platform", "Sales", "Support", "Research"]:
                planned = rng.randint(80, 400)
                rows.append([cc, str(planned), str(int(planned * rng.uniform(0.85, 1.1)))])
            table = Table(rows, hAlign="LEFT")
            table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                       ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
            story += [table, Spacer(1, 8)]
        if idx < len(headings):
            story.append(PageBreak())

    SimpleDocTemplate(str(path), pagesize=A4, title=title, author=COMPANY,
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm).build(story, onFirstPage=footer, onLaterPages=footer)
    return len(headings)


def locate_page(pdf_path: Path, probe: str) -> int | None:
    """1-based page number whose text contains the probe (whitespace-normalised)."""
    norm = lambda s: re.sub(r"\s+", " ", s)
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            if norm(probe) in norm(page.get_text()):
                return i
    return None


# --------------------------------------------------------------------------- #
# CSV and Markdown generation
# --------------------------------------------------------------------------- #
CSV_SPECS = {
    ("hr", "confidential"): ("salary_bands", ["band", "role_family", "min_inr_lakh", "max_inr_lakh", "review_cycle"]),
    ("finance", "internal"): ("expense_ledger", ["entry_id", "cost_centre", "category", "amount_inr", "approved_by", "month"]),
    ("finance", "confidential"): ("budget_lines", ["line_id", "cost_centre", "fiscal_year", "allocated_inr_lakh", "owner"]),
    ("engineering", "internal"): ("incident_log", ["incident_id", "service", "severity", "duration_min", "root_cause"]),
    ("legal", "internal"): ("contract_register", ["contract_id", "counterparty", "value_inr_lakh", "renewal_month", "status"]),
}


def csv_row(rng, dept, name, i):
    if dept == "hr":
        return [f"B{rng.randint(1, 8)}", rng.choice(["Engineering", "Sales", "Support", "Design"]),
                (lo := rng.randint(6, 30)), lo + rng.randint(4, 15), rng.choice(["annual", "half-yearly"])]
    if name == "expense_ledger":
        return [f"E{1000 + i}", rng.choice(["Platform", "Sales", "Support", "Research"]),
                rng.choice(["travel", "software", "hardware", "training"]), rng.randint(2_000, 900_000),
                rng.choice(["R. Iyer", "S. Menon", "A. Kulkarni", "P. Shah"]), f"2026-{rng.randint(1, 11):02d}"]
    if name == "budget_lines":
        return [f"L{200 + i}", rng.choice(["Platform", "Sales", "Support", "Research"]), 2027,
                rng.randint(40, 600), rng.choice(["R. Iyer", "S. Menon", "A. Kulkarni"])]
    if dept == "engineering":
        return [f"INC-{3000 + i}", rng.choice(["auth", "billing", "search", "ingest", "gateway"]),
                rng.choice(["SEV1", "SEV2", "SEV3"]), rng.randint(5, 240),
                rng.choice(["bad config push", "disk pressure", "expired certificate", "dependency timeout"])]
    return [f"C-{500 + i}", rng.choice(["Harlow Freight Ltd", "Cobalt Cloud", "Arden Logistics", "Veritas Audit LLP"]),
            rng.randint(5, 220), f"{rng.randint(1, 12):02d}", rng.choice(["active", "in renewal", "expired"])]


MD_SPECS = {
    "hr": ("public", "Employee FAQ", [
        ("How do I request a copy of my employment letter?", "Raise a ticket with People Operations through the HR portal."),
        ("When are performance reviews held?", "Reviews take place twice a year, in April and October."),
        ("Where can I find the training catalogue?", "The catalogue is available on the learning portal under Courses.")]),
    "finance": ("public", "Investor FAQ", [
        ("Where are quarterly results published?", "Results are published on the investor relations page after each board meeting."),
        ("Does the company pay dividends?", "Dividend decisions are announced with the annual results."),
        ("Who is the statutory auditor?", "The statutory auditor is appointed at each annual general meeting.")]),
    "engineering": ("internal", "Service Restart Runbook", [
        ("Symptoms", "The service stops responding to health checks and the dashboard shows rising error rates."),
        ("Steps", "Drain traffic from the affected node, restart the service unit, and wait for the health check to pass."),
        ("Verification", "Confirm the error rate returns to baseline within ten minutes and close the alert.")]),
    "legal": ("internal", "NDA Handling Guide", [
        ("When an NDA is required", "An NDA is required before sharing any non-public product or financial information."),
        ("Who can sign", "Department heads may sign the standard template; any changes go to Corporate Legal."),
        ("Storage", "Executed copies are filed in the contract repository within five working days.")]),
}


def write_markdown(path: Path, title: str, dept: str, tier: str, doc_date: date, sections):
    lines = ["---", f"title: {title}", f"department: {dept}", f"classification: {tier}",
             f"date: {doc_date.isoformat()}", "---", "", f"# {title}", ""]
    for heading, text in sections:
        lines += [f"## {heading}", "", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw", type=Path)
    ap.add_argument("--truth", default="data/ground_truth", type=Path)
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--clean", action="store_true", help="delete existing output dirs first")
    args = ap.parse_args()

    if args.clean:
        for d in (args.out, args.truth):
            shutil.rmtree(d, ignore_errors=True)
    args.truth.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    manifest, canary_records = [], []

    def rel(p: Path) -> str:
        return p.relative_to(args.out).as_posix()

    # ---- PDFs
    for dept in DEPARTMENTS:
        for tier in TIERS:
            for doc_idx, title in enumerate(TITLES[dept][tier]):
                d = random_date(rng)
                out_dir = args.out / dept / tier
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{d.isoformat()}_{slugify(title)}.pdf"
                planted = [c for c in CANARIES if c["department"] == dept and c["tier"] == tier] if doc_idx == 0 else []
                pages = build_pdf(path, rng, dept, tier, title, d, planted)
                manifest.append(dict(path=rel(path), department=dept, access_tier=tier,
                                     tier_level=TIERS[tier], date=d.isoformat(), format="pdf",
                                     title=title, pages=pages))
                for c in planted:
                    probe = " ".join(c["text"].split()[:8])
                    canary_records.append(dict(
                        id=c["id"], department=dept, access_tier=tier, min_tier_level=TIERS[tier],
                        source=rel(path), page=locate_page(path, probe),
                        question=c["question"], expected_answer=c["answer"], planted_text=c["text"]))

    # ---- CSVs
    for (dept, tier), (name, header) in CSV_SPECS.items():
        d = random_date(rng)
        out_dir = args.out / dept / tier
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{d.isoformat()}_{name}.csv"
        n_rows = rng.randint(40, 70)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in range(n_rows):
                w.writerow(csv_row(rng, dept, name, i))
        manifest.append(dict(path=rel(path), department=dept, access_tier=tier, tier_level=TIERS[tier],
                             date=d.isoformat(), format="csv", title=name, rows=n_rows))

    # ---- Markdown
    for dept, (tier, title, sections) in MD_SPECS.items():
        d = random_date(rng)
        out_dir = args.out / dept / tier
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{d.isoformat()}_{slugify(title)}.md"
        write_markdown(path, title, dept, tier, d, sections)
        manifest.append(dict(path=rel(path), department=dept, access_tier=tier, tier_level=TIERS[tier],
                             date=d.isoformat(), format="md", title=title))

    (args.truth / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.truth / "canaries.json").write_text(json.dumps(canary_records, indent=2), encoding="utf-8")

    missing = [c["id"] for c in canary_records if c["page"] is None]
    by_fmt = {}
    for m in manifest:
        by_fmt[m["format"]] = by_fmt.get(m["format"], 0) + 1
    print(f"Generated {len(manifest)} files: {by_fmt}")
    print(f"Planted {len(canary_records)} canaries -> {args.truth / 'canaries.json'}")
    if missing:
        print(f"WARNING: could not locate page for canaries: {missing}")


if __name__ == "__main__":
    main()
