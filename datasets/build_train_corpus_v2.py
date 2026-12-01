from __future__ import annotations

import dataclasses
import hashlib
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.models import FileRecord

VALID_FIELDS = {f.name for f in dataclasses.fields(FileRecord)}


def make_rec(filename: str, text: str, status: str = "NATIVE_TEXT", size_bytes: int = 48200) -> FileRecord:
    p = Path(f"/synthetic_train/{filename}")
    sha = hashlib.sha256(f"{filename}::{text}".encode("utf-8")).hexdigest()
    kwargs = {
        "path": p,
        "name": p.name,
        "stem": p.stem,
        "extension": p.suffix.lower(),
        "size_bytes": size_bytes,
        "created_at": 1730000000.0,
        "modified_at": 1730000000.0,
        "sha256": sha,
        "extracted_text": text,
        "extraction_status": status,
    }
    return FileRecord(**{k: v for k, v in kwargs.items() if k in VALID_FIELDS})


AUGMENTED_SAMPLES: List[Tuple[str, FileRecord]] = [
    # --- Work_Professional (+35) ---
    ("Work_Professional", make_rec("Q4_Enterprise_Cloud_Migration_Proposal.pdf", "Executive Summary. Prepared for Apex Retail Pvt Ltd. Project Scope of Work (SOW): Phase 1 infrastructure discovery, Phase 2 Kubernetes cluster setup, Phase 3 cutover. Estimated commercial budget INR 18,50,000. Deliverables and SLA milestones attached.")),
    ("Work_Professional", make_rec("Mutual_NDA_Vendor_Onboarding_2026.docx", "MUTUAL NON-DISCLOSURE AGREEMENT. This Agreement is entered into between Horizon Logistics Ltd and NovaTech Solutions. Confidential Information shall not be disclosed to any third party for a period of three years from the Effective Date.")),
    ("Work_Professional", make_rec("Sprint_14_Retrospective_and_Minutes.pdf", "Minutes of Meeting (MoM) - Product Engineering Sync. Attendees: R. Sharma, A. Verma, K. Nair. Agenda: API latency bottleneck, release blockers. Action Items: Migrate Redis cache by Friday; update deployment runbook.")),
    ("Work_Professional", make_rec("Information_Security_SOP_v3.pdf", "Standard Operating Procedure (SOP-SEC-014). Purpose: Define incident escalation workflow, role-based access control reviews, and quarterly SOC2 compliance audits across production environments.")),
    ("Work_Professional", make_rec("Series_A_Investor_Pitch_Deck.pptx", "Slide 1: B2B Supply Chain Copilot. Slide 2: Total Addressable Market $4.2B. Slide 3: Annual Recurring Revenue (ARR) grew 3.1x YoY with 118% Net Dollar Retention. Slide 4: Go-to-Market strategy and enterprise pipeline.")),
    ("Work_Professional", make_rec("Master_Services_Agreement_Draft.pdf", "MASTER SERVICES AGREEMENT. Client engages Service Provider to deliver custom analytics dashboards per Statement of Work #04. Intellectual property rights, indemnification, termination for convenience, and governing law clauses.")),
    ("Work_Professional", make_rec("Employee_Remote_Work_Policy_2026.pdf", "Human Resources Policy Circular HR-2026-09. Hybrid and Remote Work Guidelines: Core collaboration hours 11:00 AM to 4:00 PM IST, quarterly team offsites, home-office equipment reimbursement, and performance review cadence.")),
    ("Work_Professional", make_rec("document_final_v2.pdf", "Project Charter: CRM Modernization Initiative. Sponsor: VP Operations. Stakeholders: Sales Ops, IT Architecture, Customer Success. Key Milestones: Vendor selection Q1, UAT sign-off Q2, Go-Live Q3. Risk register and governance matrix.")),
    ("Work_Professional", make_rec("Vendor_SLA_and_Procurement_Contract.pdf", "VENDOR SERVICE LEVEL AGREEMENT. Uptime commitment 99.95% monthly availability. Priority-1 incident response time under 15 minutes. Service credits apply for breach of response SLA. Signed by Authorized Signatories.")),
    ("Work_Professional", make_rec("Q2_Product_Roadmap_Review.xlsx", "Quarter Q2 Initiative: Self-Serve Checkout SDK Owner: Payments Squad Status: In Progress Target Launch: 15-Jun Key Metric: +4.5% conversion lift Dependencies: Risk engine webhook")),
    ("Work_Professional", make_rec("Board_Meeting_Agenda_Pack.pdf", "CONFIDENTIAL BOARD BRIEFING. Agenda Item 1: FY26 Operating Plan and EBITDA margin bridge. Agenda Item 2: APAC expansion regulatory approval. Agenda Item 3: Executive compensation committee update.")),
    ("Work_Professional", make_rec("Client_Discovery_Workshop_Notes.docx", "Client Discovery Summary - FinEdge Capital. Current pain points: Manual KYC document triage taking 48 hours per application. Proposed solution: Automated OCR + rule validation pipeline reducing turnaround under 5 minutes.")),
    ("Work_Professional", make_rec("Internal_Office_Memorandum_042.pdf", "INTERNAL MEMORANDUM. To: All Department Heads. From: Chief Operating Officer. Subject: Annual business continuity drill scheduled for Saturday. Mandatory participation for on-call engineering leads.")),
    ("Work_Professional", make_rec("Whitepaper_Zero_Trust_Architecture.pdf", "Enterprise Whitepaper: Implementing Zero-Trust Network Access in Hybrid Workforces. Abstract: Legacy perimeter VPNs fail to protect cloud-native workloads. This paper outlines identity-aware proxy enforcement and micro-segmentation.")),
    ("Work_Professional", make_rec("RFP_Response_Data_Warehouse.pdf", "Request for Proposal (RFP #2026-88) Technical Response. Submitted by DataCraft Consulting. Architecture overview using Snowflake and dbt, team staffing matrix, project timeline (16 weeks), and commercial fee structure.")),
    ("Work_Professional", make_rec("scan_20261014_0912.pdf", "MINUTES OF WEEKLY CLIENT REVIEW. Client: Metro Pharma. Project: Warehouse ERP Rollout. Decisions: UAT environment freeze on Monday; training manual handover to regional managers; sign-off checklist reviewed.", "OCR_USED")),
    ("Work_Professional", make_rec("Marketing_Campaign_Brief_Diwali.docx", "Campaign Creative Brief: Festive Enterprise Launch. Target Audience: Mid-market CFOs and procurement heads. Key Messaging: Automate vendor reconciliation before year-end close. Channels: LinkedIn Sponsored Content, webinar series.")),
    ("Work_Professional", make_rec("Engineering_Postmortem_Outage_19.md", "Incident Postmortem INC-409: Payment Webhook Queue Backlog. Root Cause: Unbounded retry loop during upstream gateway timeout. Remediation: Added exponential backoff, circuit breaker, and PagerDuty alert threshold.")),
    ("Work_Professional", make_rec("Quarterly_Business_Review_Q3.pptx", "Q3 Quarterly Business Review (QBR). Account: Sterling Manufacturing. Adoption Metrics: 1,420 active seats (+22% QoQ). Support Tickets Resolved: 98.4% within SLA. Q4 Expansion Opportunities.")),
    ("Work_Professional", make_rec("Consulting_Retainer_Agreement.pdf", "ADVISORY AND CONSULTING AGREEMENT. Consultant shall provide strategic product management advisory services for 20 hours per month. Deliverables include monthly architecture audits and executive briefings.")),
    ("Work_Professional", make_rec("Sales_Playbook_Enterprise_2026.pdf", "Enterprise Sales Playbook. Discovery qualification framework (MEDDIC), competitive battlecards, objection handling for security reviews, and standard enterprise discount approval matrix.")),
    ("Work_Professional", make_rec("HR_Appraisal_Calibration_Guidelines.pdf", "Manager Guide: Annual Performance Calibration. Rating scale definitions (Exceeds Expectations, Meets Expectations, Needs Improvement), promotion nomination packet requirements, and bias mitigation checklist.")),
    ("Work_Professional", make_rec("Project_Status_Report_Week12.pdf", "Weekly Project Status Report. Overall RAG Status: AMBER. Completed this week: API gateway integration and load testing at 2,000 RPS. Blockers: Pending firewall whitelisting from client security team.")),
    ("Work_Professional", make_rec("Data_Processing_Addendum_GDPR.pdf", "DATA PROCESSING ADDENDUM (DPA). Pursuant to Article 28 of the GDPR, Processor shall implement technical and organizational security measures, sub-processor notification rules, and 72-hour breach reporting.")),
    ("Work_Professional", make_rec("Product_Requirements_Document_SSO.docx", "PRD: Enterprise SAML 2.0 & OIDC Single Sign-On. User Stories: As an IT admin, I want to enforce Okta SSO and SCIM user provisioning so employees can log in securely. Acceptance Criteria and rollout plan.")),
    ("Work_Professional", make_rec("Hinglish_Client_Meeting_Notes.txt", "Client call notes - Sharma Traders ERP project. Client ne bola ki inventory module ka UAT next week tak complete chahiye. Commercial proposal aur AMC terms Friday tak bhejne hain. Action item: Rahul will share updated SOW.")),
    ("Work_Professional", make_rec("Partner_Channel_Agreement.pdf", "CHANNEL RESELLER AGREEMENT. Territory: India and Southeast Asia. Partner tier requirements, deal registration protection rules, co-marketing fund guidelines, and quarterly revenue targets.")),
    ("Work_Professional", make_rec("Architecture_Decision_Record_007.md", "ADR-007: Adopt Event-Driven Kafka Backbone for Order Fulfillment. Context: Synchronous REST calls between billing and warehouse services cause cascading latency. Decision and trade-offs documented for engineering team.")),
    ("Work_Professional", make_rec("Supply_Chain_Audit_Report_2026.pdf", "Internal Operational Audit: Cold-Chain Logistics Vendors. Executive findings across 12 regional hubs, corrective action plans (CAPA), warehouse compliance scores, and procurement recommendations.")),
    ("Work_Professional", make_rec("file_99812.pdf", "STATEMENT OF WORK NO. 03. Project: Mobile Field Service App. Scope: Offline sync engine, barcode scanning, supervisor approval dashboard. Fixed-price milestone schedule: 30% kickoff, 40% beta delivery, 30% production handover.")),
    ("Work_Professional", make_rec("Investor_Monthly_Update_Oct.pdf", "Investor Update - October 2026. Highlights: Closed 4 enterprise logos, reduced net burn by 18%, hired VP Engineering. Lowlights: Longer procurement cycles in banking vertical. Asks: Introductions to retail CIOs.")),
    ("Work_Professional", make_rec("Compliance_Whistleblower_Policy.pdf", "Corporate Governance Policy: Ethics and Whistleblower Protection. Scope: Applies to all full-time employees, contractors, and board members. Confidential reporting hotline and Audit Committee investigation procedure.")),
    ("Work_Professional", make_rec("Brand_Guidelines_Manual_2026.pdf", "Corporate Brand Identity & Communication Standards. Primary typography, official logo lockups, presentation slide templates, press release boilerplate, and external co-branding approval workflow.")),
    ("Work_Professional", make_rec("Customer_Success_Onboarding_SOP.pdf", "Enterprise Customer Onboarding Playbook. Day 1 Kickoff call agenda, Day 7 data migration checkpoint, Day 30 executive sponsor check-in, and health-score escalation triggers.")),
    ("Work_Professional", make_rec("Commercial_Quotation_Software_Licenses.pdf", "COMMERCIAL PROPOSAL & LICENSING QUOTE. Prepared for Zenith Telecom. 250 Enterprise User Seats @ USD 480/seat/year, Dedicated Implementation Support, and 24x7 Platinum SLA. Valid for 30 days.")),

    # --- Home_Household (+30) ---
    ("Home_Household", make_rec("Residential_Rent_Agreement_2026.pdf", "LEAVE AND LICENSE / RENT AGREEMENT. Executed between Mr. Suresh Kulkarni (Landlord/Licensor) and Mr. Rohan Mehta (Tenant/Licensee) for Flat No. 402, Green Valley Apartments. Monthly rent INR 28,000, Security Deposit INR 1,00,000, Lock-in period 6 months.")),
    ("Home_Household", make_rec("LG_Front_Load_Washing_Machine_Manual.pdf", "OWNER'S MANUAL - Front Load Direct Drive Washing Machine. Safety instructions, installation leveling guide, detergent dispenser usage, tub clean maintenance cycle, and troubleshooting error codes OE, UE, dE.")),
    ("Home_Household", make_rec("Bosch_Dishwasher_Extended_Warranty.pdf", "MANUFACTURER WARRANTY CERTIFICATE. Product: Bosch 13 Place Settings Dishwasher. Serial Number: BSH-8849201-IN. Warranty Period: 2 Years Comprehensive + 10 Years Anti-Rust Tub Warranty from date of installation.")),
    ("Home_Household", make_rec("Housing_Society_AGM_Notice_2026.pdf", "SHANTI NIKETAN CO-OPERATIVE HOUSING SOCIETY LTD. Notice of Annual General Body Meeting (AGM). Agenda: Approval of annual maintenance charges, lift modernization vendor selection, basement parking allocation, and solar rooftop installation.")),
    ("Home_Household", make_rec("DPS_School_Circular_Annual_Day.pdf", "DELHI PUBLIC SCHOOL - PARENT CIRCULAR. Dear Parents, Annual Day rehearsal schedule for Classes IV to VIII, costume measurement dates, PTM (Parent-Teacher Meeting) slot booking, and winter uniform guidelines.")),
    ("Home_Household", make_rec("Class_6_Term1_Report_Card.pdf", "PROGRESS REPORT CARD - Academic Session 2026-27. Student Name: Aarav Verma, Class VI-B. Subjects: English A1, Mathematics A1, Science A2, Social Studies A1, Hindi B1. Class Teacher Remarks: Attentive and participates actively.")),
    ("Home_Household", make_rec("Municipal_Property_Tax_Assessment_2026.pdf", "MUNICIPAL CORPORATION PROPERTY TAX DEMAND NOTICE. Property ID: PROP-09-4412. Owner Name: Anita Sharma. Residential Flat Area: 1,350 sq ft. Annual Rateable Value and rebate details for timely payment.")),
    ("Home_Household", make_rec("Sourdough_Bread_and_Pizza_Recipe.pdf", "Artisan Sourdough Country Loaf Recipe. Ingredients: 500g bread flour, 375g warm water (75% hydration), 100g active levain starter, 10g sea salt. Instructions: Autolyse 45 minutes, stretch and fold every 30 minutes, bulk ferment 4 hours, bake in Dutch oven at 230C.")),
    ("Home_Household", make_rec("Daikin_Split_AC_User_Guide.pdf", "DAIKIN INVERTER SPLIT AIR CONDITIONER OPERATION MANUAL. Remote controller buttons, Econo mode, Quiet operation, air filter cleaning every 2 weeks, and R32 refrigerant safety precautions.")),
    ("Home_Household", make_rec("scan_home_0014.pdf", "FLAT RENTAL LEASE RENEWAL ADDENDUM. Landlord and Tenant mutually agree to extend the residential tenancy at B-704 Palm Grove Residency for 11 months with a 5% escalation in monthly rent.", "OCR_USED")),
    ("Home_Household", make_rec("Kent_RO_Water_Purifier_AMC_Card.pdf", "SERVICE & FILTER REPLACEMENT RECORD - RO Water Purifier. Sediment filter, activated carbon filter, and RO membrane replacement schedule. Customer helpline and annual maintenance contract card.")),
    ("Home_Household", make_rec("Apartment_Interior_Carpentry_Checklist.xlsx", "Room Master Bedroom Item Modular Wardrobe Dimensions 7ft x 8ft Laminate Finish Matte Oak Status Hardware Delivered Room Kitchen Item Tall Pantry Unit Status Measurements Approved")),
    ("Home_Household", make_rec("Society_Water_Tank_Cleaning_Notice.pdf", "RESIDENT WELFARE ASSOCIATION (RWA) NOTICE. Overhead and underground domestic water tank cleaning will be carried out on Sunday between 9:00 AM and 3:00 PM. Residents are requested to store sufficient water in advance.")),
    ("Home_Household", make_rec("Sony_Bravia_OLED_TV_Setup_Guide.pdf", "SONY BRAVIA 4K OLED TELEVISION REFERENCE GUIDE. Wall-mount bracket VESA specifications, HDMI eARC soundbar connection, picture calibration settings, and safety warnings.")),
    ("Home_Household", make_rec("Kids_Summer_Camp_Brochure_2026.pdf", "Junior Robotics & Swimming Summer Camp for Ages 7-13. Timings: 9:30 AM to 12:30 PM Monday to Friday. Required kit: Swimwear, towel, water bottle, and parent consent form.")),
    ("Home_Household", make_rec("IMG_20260918_194512.jpg", "WARRANTY REGISTRATION CARD. Appliance: Philips Air Fryer HD9252. Model Serial No: PH9252-7741. Keep original retail invoice for 24-month domestic household warranty service.", "OCR_USED")),
    ("Home_Household", make_rec("Hinglish_Society_Notice.txt", "RWA Notice - Sabhi residents ko inform kiya jata hai ki Sunday subah 10 baje society park mein Diwali celebration aur maintenance committee meeting hogi. Apne flat ka parking sticker gate guard se collect kar lein.")),
    ("Home_Household", make_rec("IKEA_PAX_Wardrobe_Assembly_Instructions.pdf", "IKEA PAX Wardrobe Frame Assembly Manual. Tools required: Phillips screwdriver, rubber mallet, spirit level. Wall anchoring safety bracket must be secured to prevent tip-over injury.")),
    ("Home_Household", make_rec("Home_Pest_Control_Service_Report.pdf", "RESIDENTIAL PEST MANAGEMENT SERVICE SLIP. Treatment Type: Odorless Herbal Gel & Cockroach Control for 3BHK Apartment. Safe for children and pets after 2 hours ventilation. 90-day service warranty.")),
    ("Home_Household", make_rec("Paneer_Tikka_Masala_Family_Recipe.docx", "Restaurant-Style Paneer Tikka Masala. Marinade: Hung curd, Kashmiri red chilli powder, ginger-garlic paste, kasuri methi, mustard oil. Gravy: Charred tomatoes, cashews, cream, garam masala. Prep time 30 mins.")),
    ("Home_Household", make_rec("Tenant_Police_Verification_Form.pdf", "RESIDENTIAL TENANT INFORMATION & POLICE VERIFICATION FORM. Premises Address: Flat 12B, Rosewood Heights. Landlord Details, Tenant Permanent Address, Family Members residing in flat, and emergency contact.")),
    ("Home_Household", make_rec("Dyson_V15_Vacuum_Maintenance_Guide.pdf", "DYSON CORDLESS VACUUM CLEANER USER MANUAL. Washing the HEPA filter in cold water, clearing brush bar blockages, battery charging dock installation, and boost mode runtime.")),
    ("Home_Household", make_rec("School_Fee_Structure_and_Bus_Routes.pdf", "ST. XAVIER'S HIGH SCHOOL - Transport Route & Term Calendar 2026-27. Bus Route #14 pickup timings, Parent-Teacher interaction dates, and summer vacation schedule.")),
    ("Home_Household", make_rec("Pet_Vaccination_and_Grooming_Log.pdf", "CANINE HEALTH & GROOMING RECORD. Pet Name: Bruno (Golden Retriever). Annual rabies booster date, deworming tablet schedule, tick prevention, and veterinary clinic contact.")),
    ("Home_Household", make_rec("Home_Electrical_DB_Circuit_Diagram.pdf", "RESIDENTIAL DISTRIBUTION BOARD (MCB/RCCB) CIRCUIT LABELING. Kitchen 20A Geyser, Master Bedroom 16A Split AC, Living Room 6A Lighting, Inverter Backup Circuit layout.")),
    ("Home_Household", make_rec("IFB_Microwave_Oven_Cookbook_Manual.pdf", "IFB 30L CONVECTION MICROWAVE OVEN USER MANUAL & STARTER RECIPES. Grill and convection preheating instructions, microwave-safe cookware guide, and child lock activation.")),
    ("Home_Household", make_rec("House_Painting_Color_Codes_AsianPaints.txt", "Living room walls: Morning Glory (7214) Royale Luxury Emulsion. Master bedroom accent wall: Slate Grey (8291). Ceiling: Pure White. Primer and putty coats completed.")),
    ("Home_Household", make_rec("Gardening_Balcony_Plant_Care_Guide.pdf", "Urban Balcony Kitchen Garden Guide. Growing tomatoes, coriander, mint, and basil in terracotta pots. Potting mix ratio (cocopeat, vermicompost, garden soil) and neem oil spray schedule.")),
    ("Home_Household", make_rec("doc_77310.pdf", "HOUSEHOLD INVENTORY & PACKERS MOVERS LIST. Carton 01: Kitchen utensils and glassware. Carton 02: Bed linens and curtains. Carton 03: Books and board games. Furniture dismantling checklist.")),
    ("Home_Household", make_rec("Samsung_Refrigerator_Warranty_Policy.pdf", "SAMSUNG DIGITAL INVERTER REFRIGERATOR WARRANTY TERMS. 1-year comprehensive warranty on refrigerator and 20-year warranty on Digital Inverter Compressor for domestic household use only.")),

    # --- Personal_IDs_Records (+12) ---
    ("Personal_IDs_Records", make_rec("Aadhaar_Card_Masked_Copy.pdf", "GOVERNMENT OF INDIA - UNIQUE IDENTIFICATION AUTHORITY OF INDIA (UIDAI). Aadhaar Number: [Aadhaar Redacted]. Name: Vikramaditya Rao. DOB: 14/08/1996. Gender: Male. Address: Sector 62, Noida, Uttar Pradesh.", "OCR_USED")),
    ("Personal_IDs_Records", make_rec("PAN_Card_ePAN_NSDL.pdf", "INCOME TAX DEPARTMENT - GOVT. OF INDIA. Permanent Account Number (PAN): ABCPR4829K. Name: VIKRAMADITYA RAO. Father's Name: SURENDRA RAO. Date of Birth: 14/08/1996.")),
    ("Personal_IDs_Records", make_rec("Indian_Passport_Front_Back_Scan.pdf", "REPUBLIC OF INDIA - PASSPORT. Type: P. Country Code: IND. Passport No: Z4928174. Surname: RAO. Given Names: VIKRAMADITYA. Nationality: INDIAN. Date of Issue: 12/03/2022. Date of Expiry: 11/03/2032.", "OCR_USED")),
    ("Personal_IDs_Records", make_rec("Driving_Licence_SmartCard_Scan.jpg", "INDIAN UNION DRIVING LICENCE - UTTAR PRADESH. DL No: UP16 20180049281. Valid Till (NT): 13/08/2038. Class of Vehicle: MCWG, LMV. Blood Group: O+.", "OCR_USED")),
    ("Personal_IDs_Records", make_rec("Vehicle_RC_Registration_Certificate.pdf", "CERTIFICATE OF REGISTRATION - FORM 23A. Registration No: DL01CAB4921. Owner Name: ANANYA VERMA. Chassis No: MA3EJKD1S00849210. Engine No: K12MN7482910. Fuel: PETROL. Registration Validity: 15 Years.")),
    ("Personal_IDs_Records", make_rec("Voter_ID_EPIC_Card.pdf", "ELECTION COMMISSION OF INDIA - ELECTOR PHOTO IDENTITY CARD. EPIC No: YXZ4928104. Elector's Name: ANANYA VERMA. Assembly Constituency: New Delhi. Polling Station details.")),
    ("Personal_IDs_Records", make_rec("Birth_Certificate_Municipal_Registry.pdf", "CERTIFICATE OF BIRTH. Issued under Section 12/17 of the Registration of Births and Deaths Act, 1969. Name of Child: Aarav Verma. Date of Birth: 22-05-2015. Place of Birth: Max Super Speciality Hospital.")),
    ("Personal_IDs_Records", make_rec("Marriage_Registration_Certificate.pdf", "CERTIFICATE OF MARRIAGE. Registered under the Hindu Marriage Act, 1955. Bridegroom: Rohan Mehta. Bride: Priya Nair. Date of Marriage: 18-11-2021. Registration Serial No: MAR/2021/09482.")),
    ("Personal_IDs_Records", make_rec("Notarized_Name_Change_Affidavit.pdf", "AFFIDAVIT BEFORE THE EXECUTIVE MAGISTRATE / NOTARY PUBLIC. I, solemnly affirm and declare on oath that my maiden name and married name refer to one and the same person.")),
    ("Personal_IDs_Records", make_rec("Vehicle_PUC_Pollution_Certificate.pdf", "POLLUTION UNDER CONTROL (PUC) CERTIFICATE. Vehicle Reg No: DL01CAB4921. Bharat Stage VI. Measured CO%: 0.02 (Prescribed Limit: 0.30). Result: PASS. Valid Upto: 14-05-2027.")),
    ("Personal_IDs_Records", make_rec("Domicile_and_Residence_Certificate.pdf", "OFFICE OF THE SUB-DIVISIONAL MAGISTRATE. DOMICILE CERTIFICATE. Certified that the applicant is a permanent bona fide resident of the State of Uttar Pradesh.")),
    ("Personal_IDs_Records", make_rec("IMG_id_scan_front.png", "PERMANENT ACCOUNT NUMBER CARD. Govt of India. PAN: KLMPS9104D. Signature and QR Code verified.", "OCR_USED")),

    # --- Health_Medical (+5) ---
    ("Health_Medical", make_rec("Thyrocare_Full_Body_Blood_Report.pdf", "PATHOLOGY LABORATORY REPORT. Complete Blood Count (CBC), HbA1c: 5.4%, Lipid Profile, Liver Function Test (LFT), Vitamin D Total: 28.4 ng/mL, TSH: 2.35 uIU/mL. Verified by MD Pathologist.")),
    ("Health_Medical", make_rec("OPD_Doctor_Prescription_Dr_Kapoor.jpg", "Apollo Clinic Outpatient Prescription. Diagnosis: Acute Viral Pharyngitis. Rx: 1. Tab Paracetamol 650mg SOS fever, 2. Warm saline gargles thrice daily, 3. Steam inhalation. Review after 5 days.", "OCR_USED")),
    ("Health_Medical", make_rec("Hospital_Discharge_Summary_Fortis.pdf", "DISCHARGE SUMMARY - Department of Orthopedics. Patient admitted with right ankle ligament sprain. Course in hospital: Conservative management, immobilization, physiotherapy advised at discharge.")),
    ("Health_Medical", make_rec("MRI_Lumbar_Spine_Radiology_Report.pdf", "DEPARTMENT OF RADIOLOGY & IMAGING. MRI LS SPINE: Mild disc bulge at L4-L5 without significant neural foraminal narrowing. Normal conus medullaris.")),
    ("Health_Medical", make_rec("Cashless_Health_Insurance_TPA_Approval.pdf", "MEDI ASSIST TPA - CASHLESS AUTHORIZATION LETTER. Policy No: HLT-9928174. Hospital: Manipal Hospital. Approved Pre-Authorization Amount: INR 65,000 for inpatient procedure.")),

    # --- Travel (+5) ---
    ("Travel", make_rec("IndiGo_Boarding_Pass_DEL_BLR.pdf", "BOARDING PASS - IndiGo Airlines. Flight: 6E-2145. From: NEW DELHI (DEL) T1 to BENGALURU (BLR). PNR: K8M9PQ. Seat: 14A. Boarding Gate: 22. Boarding Time: 06:45.")),
    ("Travel", make_rec("IRCTC_Train_E_Ticket_Rajdhani.pdf", "IRCTC ELECTRONIC RESERVATION SLIP (ERS). Train No/Name: 12952 / MUMBAI RAJDHANI. PNR: 2849104821. Class: 2A (AC 2 Tier). Coach: A1, Berth: 23 (Lower). Boarding: NDLS.")),
    ("Travel", make_rec("Booking_com_Hotel_Confirmation_Goa.pdf", "HOTEL RESERVATION CONFIRMATION. Property: Taj Fort Aguada Resort & Spa, Goa. Check-in: Friday 18 Dec 2026. Check-out: Monday 21 Dec 2026. Room: Superior Garden View with Breakfast.")),
    ("Travel", make_rec("Schengen_Tourist_Visa_Approval_Letter.pdf", "EMBASSY CONSULAR SECTION - SHORT-STAY VISA (TYPE C) DECISION. Purpose of Travel: Tourism. Duration of Stay: 15 Days. Multiple Entry Schengen Visa granted.")),
    ("Travel", make_rec("International_Travel_Insurance_Certificate.pdf", "OVERSEAS TRAVEL INSURANCE POLICY. Coverage: Medical Emergency & Evacuation USD 100,000, Checked Baggage Loss, Trip Delay. Destination: Europe / Schengen Zone.")),
]


def main() -> None:
    src_path = REPO_ROOT / "datasets" / "train_14cat_corpus.pkl"
    dst_path = REPO_ROOT / "datasets" / "train_14cat_corpus_v2.pkl"

    with open(src_path, "rb") as f:
        payload = pickle.load(f)

    records: List[FileRecord] = list(payload["records"])
    labels: List[str] = list(payload["labels"])

    test_hashes = set()
    test_dir = REPO_ROOT / "datasets" / "test_set_v1"
    if test_dir.exists():
        for fp in test_dir.rglob("*"):
            if fp.is_file():
                test_hashes.add(hashlib.sha256(fp.read_bytes()).hexdigest())

    existing_hashes = {r.sha256 for r in records if r.sha256}
    added = 0
    for lbl, rec in AUGMENTED_SAMPLES:
        assert rec.sha256 not in test_hashes, f"Leakage detected for {rec.name}"
        if rec.sha256 not in existing_hashes:
            records.append(rec)
            labels.append(lbl)
            existing_hashes.add(rec.sha256)
            added += 1

    with open(dst_path, "wb") as f:
        pickle.dump({"records": records, "labels": labels}, f)

    print(f"Saved {dst_path} with {len(records)} total records (+{added} new weak-class records; 0 test_set_v1 hash collisions).")
    for k, v in sorted(Counter(labels).items()):
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
