"""Generate a small synthetic corpus of realistic policy PDFs.

Lets the pipeline be built, tested and evaluated before real documents exist.
Every fact here is invented, and every number is deliberate: they give the
eval set unambiguous ground truth ("how many sick leave days?").

    python make_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

import config

DOCUMENTS: dict[str, list[tuple[str, list[str]]]] = {
    "employee_leave_policy.pdf": [
        (
            "1. Annual Leave",
            [
                "Permanent employees are entitled to 18 days of paid annual leave per "
                "calendar year, accrued at 1.5 days per completed month of service.",
                "Employees on fixed-term contracts receive 5 days of annual leave per "
                "calendar year regardless of contract length.",
                "Leave accrual begins on the first day of employment. Accrual is "
                "credited monthly in arrears on the last working day of each month.",
            ],
        ),
        (
            "2. Sick Leave",
            [
                "Employees are entitled to 10 days of paid sick leave per calendar year.",
                "A medical certificate is required for any absence exceeding 3 "
                "consecutive working days.",
                "Sick leave may not be taken in blocks of fewer than 4 hours.",
                "Unused sick leave does not accrue and cannot be carried into the "
                "following year.",
            ],
        ),
        (
            "3. Maternity and Adoption Leave",
            [
                "Employees are entitled to 26 weeks of maternity leave.",
                "The first 12 weeks are paid in full. The remaining 14 weeks are unpaid.",
                "Employees may return to work after 6 weeks, subject to a medical "
                "clearance and an approved flexible working arrangement.",
            ],
        ),
        (
            "4. Carry-Over and Expiry",
            [
                "A maximum of 5 unused days of annual leave may be carried into the "
                "following calendar year.",
                "Carried-over days must be used before 31 March, after which they "
                "expire without compensation.",
                "Carry-over beyond 5 days requires written approval from a department "
                "director and a documented business need.",
            ],
        ),
        (
            "5. Requesting Leave",
            [
                "All leave must be requested through Workday at least 5 working days "
                "before the intended start date.",
                "Requests of 10 working days or more require approval at least 15 "
                "working days in advance.",
                "The line manager approves or declines within 3 working days of "
                "receiving the request.",
            ],
        ),
        (
            "6. Bereavement Leave",
            [
                "Employees are entitled to 5 days of paid bereavement leave for the "
                "death of a parent, spouse, or child.",
                "3 days are granted for the death of a sibling, grandparent, or "
                "in-law.",
                "Additional unpaid bereavement leave may be requested where travel or "
                "local funeral customs require it.",
            ],
        ),
        (
            "7. Partner and Parental Leave",
            [
                "Partners of new parents are entitled to 6 weeks of paid leave, which "
                "must be taken within 12 months of the birth or placement.",
                "This entitlement is separate from, and does not reduce, maternity or "
                "adoption leave.",
                "Leave may be split into at most 3 separate periods.",
            ],
        ),
        (
            "8. Unpaid Leave",
            [
                "Employees on permanent contracts may request unpaid leave for "
                "personal reasons, subject to manager approval.",
                "Unpaid leave does not accrue and does not count toward service length "
                "for annual leave accrual purposes.",
                "Extended unpaid leave beyond 12 weeks requires HR director approval.",
            ],
        ),
        (
            "9. Sabbatical",
            [
                "Employees with at least 7 years of continuous service may request a "
                "paid sabbatical of up to 8 weeks.",
                "A sabbatical does not accrue annual leave during its duration and may "
                "be taken only once every 7 years.",
                "Sabbatical requests must be submitted at least 6 months in advance.",
            ],
        ),
        (
            "10. Leave During Notice Period",
            [
                "Employees serving notice may not take annual leave during the notice "
                "period unless the employer agrees in writing.",
                "This restriction does not apply to sick leave, bereavement leave, or "
                "leave agreed as part of a settlement.",
            ],
        ),
    ],
    "it_security_policy.pdf": [
        (
            "1. Authentication",
            [
                "Passwords must be at least 14 characters long and must not be reused "
                "across any other service.",
                "Multi-factor authentication is mandatory on all systems that handle "
                "Confidential or Restricted data.",
                "Multi-factor authentication must be re-enrolled within 24 hours if a "
                "device is lost or replaced.",
                "Accounts are locked for 15 minutes after 5 consecutive failed login "
                "attempts.",
            ],
        ),
        (
            "2. Data Classification",
            [
                "All data is classified into four tiers: Public, Internal, "
                "Confidential, and Restricted.",
                "Restricted data includes payroll records, customer payment details, "
                "and cryptographic keys.",
                "Restricted data must never be stored on personal devices or in "
                "consumer file-sharing accounts.",
                "Confidential data may be shared internally on a need-to-know basis "
                "only.",
            ],
        ),
        (
            "3. Devices and Removable Media",
            [
                "Company laptops must use full-disk encryption, enforced by MDM.",
                "Screen locks must activate after 5 minutes of inactivity.",
                "Removable media is prohibited unless it is encrypted and registered "
                "with the Security team in advance.",
                "Personal devices may access email and chat only, never file shares "
                "or internal admin tools.",
            ],
        ),
        (
            "4. Incident Reporting",
            [
                "Any suspected security incident must be reported to the Security "
                "team within 1 hour of discovery.",
                "Reporting must use the incident hotline or the #security-incident "
                "channel, and must not wait for confirmation that an incident "
                "actually occurred.",
                "Failed logins, unexpected MFA prompts, and unrecognised devices are "
                "all reportable.",
            ],
        ),
        (
            "5. Remote Work",
            [
                "A VPN connection is mandatory for all access to internal systems "
                "from outside the corporate network.",
                "Public Wi-Fi may be used only with the VPN active; open hotspots "
                "without a VPN are prohibited.",
            ],
        ),
        (
            "6. Software Installation",
            [
                "Only software from the approved catalogue may be installed on "
                "company devices.",
                "Any software requiring administrator privileges must be requested via "
                "the IT service desk and approved before installation.",
                "Unapproved software found on a device may be removed without notice "
                "and may result in disciplinary action.",
            ],
        ),
        (
            "7. Email and Phishing",
            [
                "Phishing emails must be reported using the Report Phish button and "
                "must never be forwarded to colleagues.",
                "Business email addresses may not be used for personal commercial "
                "correspondence.",
                "Unexpected requests to change payment details must always be verified "
                "by phone using a number from the corporate directory, never one "
                "supplied in the message.",
            ],
        ),
        (
            "8. Physical Security",
            [
                "Office badge access must be worn visibly at all times in company "
                "premises.",
                "Visitors must be escorted at all times and must not be left "
                "unaccompanied in restricted areas.",
                "Lost or stolen badges must be reported to reception within 2 hours so "
                "access can be revoked.",
            ],
        ),
        (
            "9. Access Reviews",
            [
                "System access is reviewed quarterly by each employee's line manager.",
                "Access for employees who have left the company must be revoked within "
                "24 hours of their final working day.",
                "Shared accounts are prohibited; every action must be attributable to "
                "an individual.",
            ],
        ),
        (
            "10. Third Parties and Vendors",
            [
                "Third parties with access to Confidential data must sign a data "
                "processing agreement before access is granted.",
                "Vendors may not store company data outside their approved hosting "
                "regions.",
                "Security assessments of third parties are refreshed annually, and "
                "immediately where a material change occurs.",
            ],
        ),
    ],
    "travel_expense_policy.pdf": [
        (
            "1. Pre-Approval",
            [
                "All travel must be approved before booking. Booking without approval "
                "is not reimbursable.",
                "Trips with an expected total cost above 500 USD require additional "
                "sign-off from a department director.",
                "Approval requests must be submitted at least 7 working days before "
                "departure.",
            ],
        ),
        (
            "2. Air Travel and Class of Service",
            [
                "Economy class is the standard for all flights.",
                "Premium economy is permitted for flights longer than 6 hours, with "
                "manager approval.",
                "Business class requires director approval and is permitted only for "
                "flights longer than 10 hours.",
            ],
        ),
        (
            "3. Accommodation",
            [
                "The hotel rate cap is 150 USD per night for domestic travel.",
                "The hotel rate cap is 250 USD per night for international travel.",
                "Where no compliant hotel is available within 2 km of the destination, "
                "a rate exception may be approved retrospectively with receipts.",
            ],
        ),
        (
            "4. Meals and Incidental Costs",
            [
                "The meal allowance is 50 USD per day for domestic travel.",
                "The meal allowance is 75 USD per day for international travel.",
                "Alcohol is not reimbursable except at client entertainment events "
                "approved in advance, and must be itemised on the receipt.",
            ],
        ),
        (
            "5. Reimbursement",
            [
                "Itemised receipts are required for any single expense above 25 USD.",
                "Credit card statements are not acceptable as receipts.",
                "Expense claims must be submitted within 30 days of the transaction "
                "date, or within 60 days with written justification.",
                "Per diem advances are reconciled against actual receipts and any "
                "unspent balance must be returned within 15 days of the trip.",
            ],
        ),
        (
            "6. Ground Transport",
            [
                "Rail and coach travel at standard class are reimbursable without "
                "additional approval.",
                "Taxis and rideshare fares between the airport and the office are "
                "reimbursable in full.",
                "Personal vehicle mileage is reimbursed at 0.45 USD per mile for "
                "approved business journeys, claimed via the expenses system rather "
                "than as receipts.",
            ],
        ),
        (
            "7. Booking and Payment",
            [
                "All travel must be booked through the corporate booking platform to "
                "maintain duty of care and negotiated rates.",
                "Prices found elsewhere do not justify booking outside the platform "
                "without a documented exception.",
                "Personal credit cards may be used where the platform is unavailable, "
                "provided the receipt is submitted with the claim.",
            ],
        ),
        (
            "8. Corporate Card",
            [
                "Corporate card holders must submit receipts for every transaction, "
                "irrespective of value.",
                "Card balances are cleared monthly; personal items must never be "
                "charged to the corporate card under any circumstances.",
                "Cards must not be stored with third parties or used for cash "
                "withdrawals.",
            ],
        ),
        (
            "9. Non-Reimbursable Items",
            [
                "Personal entertainment, minibar purchases, and in-room service charges "
                "are not reimbursable.",
                "Commissions, tips beyond 15 percent, and costs incurred for "
                "accompanying family members are not reimbursable.",
                "Fines and penalties arising from travel, including parking tickets, "
                "are the employee's responsibility.",
                "Travel insurance purchased privately is reimbursed only where it was "
                "required by the destination.",
            ],
        ),
        (
            "10. Cancellation and Changes",
            [
                "Cancellation fees are reimbursable where the trip was cancelled for "
                "company reasons.",
                "Where cancellation results from illness or family emergency, the "
                "original booking documentation must be attached to the claim.",
                "Changes made within 48 hours of departure require manager approval.",
            ],
        ),
    ],
}


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("DocTitle", parent=base["Title"], spaceAfter=18),
        "heading": ParagraphStyle(
            "DocHeading", parent=base["Heading2"], spaceBefore=14, spaceAfter=6
        ),
        "body": ParagraphStyle("DocBody", parent=base["BodyText"], spaceAfter=8),
    }


def build(out_dir: Path = config.DATA_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    written: list[Path] = []

    for filename, sections in DOCUMENTS.items():
        path = out_dir / filename
        story = [
            Paragraph(escape(filename.replace(".pdf", "").replace("_", " ")).title(), styles["title"])
        ]
        for index, (heading, paragraphs) in enumerate(sections):
            if index:
                story.append(Spacer(1, 6))
            story.append(Paragraph(escape(heading), styles["heading"]))
            for text in paragraphs:
                story.append(Paragraph(escape(text), styles["body"]))

        SimpleDocTemplate(str(path), pagesize=LETTER, title=filename).build(story)
        written.append(path)
        print(f"  wrote {path.name}")

    return written


if __name__ == "__main__":
    print(f"Generating sample corpus in {config.DATA_DIR}")
    build()
    print("Done. Next: `python cli.py index`")
