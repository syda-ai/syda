// Curated synthetic samples for the landing page. Each record references a record
// in the previous column (so the map's links never pass behind a card), every
// reference resolves within its industry, and the checks below are computed.

export type SampleField = { label: string; value: string; reference?: string };
export type SampleRecord = {
  id: string;
  /** Index into Industry.entities (0 = root, 1-3 = descendants). */
  level: 0 | 1 | 2 | 3;
  title: string;
  detail?: string;
  parentId?: string;
  fields: SampleField[];
  /** Root records only: the scenario path this record follows. */
  path?: string;
};
export type Industry = {
  key: "retail" | "lending" | "healthcare" | "saas";
  label: string;
  name: string;
  image: { narrow: string; wide: string; alt: string };
  /** Singular entity names, root first. */
  entities: [string, string, string, string];
  /** Column headings for the record map. */
  columns: [string, string, string, string];
  story: string;
  brief: string;
  constraints: [string, string][];
  /** A linked document rendered from one generated record. */
  document: { title: string; per: string; lines: [string, string][] };
  records: SampleRecord[];
};

const field = (label: string, value: string, reference?: boolean): SampleField => (reference ? { label, value, reference: value } : { label, value });

function child(level: 1 | 2 | 3, id: string, parentEntity: string, parentId: string, title: string, rest: SampleField[], detail?: string): SampleRecord {
  return { id, level, title, detail, parentId, fields: [field("ID", id), field(parentEntity, parentId, true), ...rest] };
}

function root(id: string, title: string, detail: string, path: string, rest: SampleField[]): SampleRecord {
  return { id, level: 0, title, detail, path, fields: [field("ID", id), ...rest, field("Path", path)] };
}

export const industries: Industry[] = [
  {
    key: "retail",
    label: "Retail",
    name: "Online retail",
    image: { narrow: "/images/syda-records-retail.webp", wide: "/images/syda-records-retail-wide.webp", alt: "Paper records for a customer, order, payment, and shipment connected by one green thread, with each record referencing the one before it." },
    entities: ["Customer", "Order", "Payment", "Shipment"],
    columns: ["Customer", "Orders", "Payments", "Shipments"],
    story: "A customer places orders. An order is paid. A paid order ships. The meaning lives in how they connect.",
    brief: "Create e-commerce data with customers, orders, payments, and shipments. Include repeat buyers and refunded orders.",
    constraints: [["Every order belongs to a customer", "Relationship"], ["Orders ship only after payment clears", "Sequence"], ["Refunded orders never ship", "Order path"]],
    document: { title: "Invoice", per: "order", lines: [["Customer", "CU-00421"], ["Order", "OR-01934"], ["Date", "Oct 12, 2026"], ["Total", "$84.20"]] },
    records: [
      root("CU-00421", "CU-00421", "Gold tier", "Repeat buyer", [field("Tier", "Gold")]),
      root("CU-00422", "CU-00422", "Silver tier", "Refund requested", [field("Tier", "Silver")]),
      root("CU-00423", "CU-00423", "New customer", "First purchase", [field("Tier", "New")]),
      child(1, "OR-01934", "Customer", "CU-00421", "Online order", [field("Date", "Oct 12, 2026"), field("Total", "$84.20")], "Oct 12, 2026"),
      child(1, "OR-01937", "Customer", "CU-00421", "Repeat order", [field("Date", "Oct 26, 2026"), field("Total", "$61.10")], "Oct 26, 2026"),
      child(1, "OR-01935", "Customer", "CU-00422", "Online order", [field("Date", "Oct 13, 2026"), field("Total", "$129.00")], "Oct 13, 2026"),
      child(1, "OR-01936", "Customer", "CU-00423", "First order", [field("Date", "Oct 14, 2026"), field("Total", "$42.50")], "Oct 14, 2026"),
      child(2, "PY-00831", "Order", "OR-01934", "Card payment", [field("Status", "Captured")]),
      child(2, "PY-00834", "Order", "OR-01937", "Card payment", [field("Status", "Captured")]),
      child(2, "PY-00832", "Order", "OR-01935", "Refunded", [field("Status", "Refunded")]),
      child(2, "PY-00833", "Order", "OR-01936", "Wallet payment", [field("Status", "Captured")]),
      child(3, "SH-00611", "Payment", "PY-00831", "Delivered", [field("Carrier", "Ground")]),
      child(3, "SH-00614", "Payment", "PY-00834", "In transit", [field("Carrier", "Express")]),
      child(3, "SH-00613", "Payment", "PY-00833", "Delivered", [field("Carrier", "Ground")]),
    ],
  },
  {
    key: "lending",
    label: "Lending",
    name: "Consumer lending",
    image: { narrow: "/images/syda-records-lending.webp", wide: "/images/syda-records-lending-wide.webp", alt: "Paper records for a loan applicant, application, credit decision, and disbursement connected by one green thread, with each record referencing the one before it." },
    entities: ["Applicant", "Application", "Decision", "Disbursement"],
    columns: ["Applicant", "Applications", "Decisions", "Disbursements"],
    story: "An applicant applies for a loan. Each application gets a decision. Only approvals are paid out. The meaning lives in how they connect.",
    brief: "Create lending data with applicants, loan applications, credit decisions, and disbursements. Include manual reviews and declines.",
    constraints: [["Every application belongs to an applicant", "Relationship"], ["Funds are disbursed only after approval", "Sequence"], ["Declined applications have no disbursement", "Decision path"]],
    document: { title: "Loan offer letter", per: "approved application", lines: [["Applicant", "AP-00421"], ["Application", "LN-01934"], ["Decision", "DC-00831 · Approved"], ["Amount", "$12,000"]] },
    records: [
      root("AP-00421", "AP-00421", "Income 84,000", "Approved", [field("Income", "84,000")]),
      root("AP-00422", "AP-00422", "Income 52,000", "Manual review", [field("Income", "52,000")]),
      root("AP-00423", "AP-00423", "Income 39,500", "Declined", [field("Income", "39,500")]),
      child(1, "LN-01934", "Applicant", "AP-00421", "Personal loan", [field("Amount", "$12,000"), field("Submitted", "Oct 12, 2026")], "Oct 12, 2026"),
      child(1, "LN-01937", "Applicant", "AP-00421", "Credit line increase", [field("Amount", "$2,500"), field("Submitted", "Oct 26, 2026")], "Oct 26, 2026"),
      child(1, "LN-01935", "Applicant", "AP-00422", "Auto loan", [field("Amount", "$18,500"), field("Submitted", "Oct 13, 2026")], "Oct 13, 2026"),
      child(1, "LN-01936", "Applicant", "AP-00423", "Personal loan", [field("Amount", "$9,000"), field("Submitted", "Oct 14, 2026")], "Oct 14, 2026"),
      child(2, "DC-00831", "Application", "LN-01934", "Approved", [field("Outcome", "Approved")]),
      child(2, "DC-00834", "Application", "LN-01937", "Approved", [field("Outcome", "Approved")]),
      child(2, "DC-00832", "Application", "LN-01935", "Referred to underwriter", [field("Outcome", "Manual review")]),
      child(2, "DC-00833", "Application", "LN-01936", "Declined", [field("Outcome", "Declined")]),
      child(3, "DB-00611", "Decision", "DC-00831", "Paid to checking", [field("Amount", "$12,000")]),
      child(3, "DB-00612", "Decision", "DC-00834", "Limit raised", [field("Amount", "$2,500")]),
    ],
  },
  {
    key: "healthcare",
    label: "Healthcare",
    name: "Patient care",
    image: { narrow: "/images/syda-connected-records.webp", wide: "/images/syda-connected-records-wide.webp", alt: "Paper records for a patient, visit, diagnosis, and treatment connected by one green thread, with each record referencing the one before it." },
    entities: ["Patient", "Visit", "Diagnosis", "Treatment"],
    columns: ["Patient", "Visits", "Diagnosis", "Treatment"],
    story: "A patient has visits. A visit has a diagnosis. A diagnosis has a treatment. The meaning lives in how they connect.",
    brief: "Create patient care data with visits, diagnoses, and treatments. Include routine follow-ups and escalated care.",
    constraints: [["Every visit belongs to a patient", "Relationship"], ["Follow-ups happen after the first visit", "Sequence"], ["Escalated care includes a specialist visit", "Care path"]],
    document: { title: "Clinical note", per: "visit", lines: [["Patient", "PT-00421"], ["Visit", "VS-01934 · Oct 12, 2026"], ["Diagnosis", "Seasonal allergy"], ["Plan", "Allergy management"]] },
    records: [
      root("PT-00421", "PT-00421", "Age 34", "Routine follow-up", [field("Age", "34")]),
      root("PT-00422", "PT-00422", "Age 67", "Escalated care", [field("Age", "67")]),
      root("PT-00423", "PT-00423", "Age 42", "Routine follow-up", [field("Age", "42")]),
      child(1, "VS-01934", "Patient", "PT-00421", "Consultation", [field("Date", "Oct 12, 2026")], "Oct 12, 2026"),
      child(1, "VS-01937", "Patient", "PT-00421", "Follow-up", [field("Date", "Oct 26, 2026")], "Oct 26, 2026"),
      child(1, "VS-01935", "Patient", "PT-00422", "Consultation", [field("Date", "Oct 13, 2026")], "Oct 13, 2026"),
      child(1, "VS-01938", "Patient", "PT-00422", "Specialist", [field("Date", "Oct 20, 2026")], "Oct 20, 2026"),
      child(1, "VS-01936", "Patient", "PT-00423", "Consultation", [field("Date", "Oct 14, 2026")], "Oct 14, 2026"),
      child(2, "DX-00831", "Visit", "VS-01934", "Seasonal allergy", [field("Diagnosis", "Seasonal allergy")]),
      child(2, "DX-00832", "Visit", "VS-01935", "Hypertension", [field("Diagnosis", "Hypertension")]),
      child(2, "DX-00833", "Visit", "VS-01936", "Migraine", [field("Diagnosis", "Migraine")]),
      child(3, "TX-00611", "Diagnosis", "DX-00831", "Allergy management", [field("Treatment", "Allergy management")]),
      child(3, "TX-00612", "Diagnosis", "DX-00832", "Specialist referral", [field("Treatment", "Specialist referral")]),
      child(3, "TX-00613", "Diagnosis", "DX-00833", "Migraine management", [field("Treatment", "Migraine management")]),
    ],
  },
  {
    key: "saas",
    label: "SaaS",
    name: "Subscription software",
    image: { narrow: "/images/syda-records-saas.webp", wide: "/images/syda-records-saas-wide.webp", alt: "Paper records for a SaaS account, user, subscription, and invoice connected by one green thread, with each record referencing the one before it." },
    entities: ["Account", "User", "Subscription", "Invoice"],
    columns: ["Account", "Users", "Subscription", "Invoices"],
    story: "An account has users. An admin owns the subscription. A subscription bills invoices. The meaning lives in how they connect.",
    brief: "Create SaaS data with accounts, users, subscriptions, and invoices. Include seat expansion and failed renewals.",
    constraints: [["Every user belongs to an account", "Relationship"], ["Invoices start after the subscription begins", "Sequence"], ["Past-due invoices lead to cancellation", "Billing path"]],
    document: { title: "Invoice", per: "billing period", lines: [["Account", "AC-00421"], ["Subscription", "SB-00831 · Team"], ["Invoice", "IN-00611"], ["Amount", "$240.00"]] },
    records: [
      root("AC-00421", "AC-00421", "Team plan", "Expanding", [field("Plan", "Team")]),
      root("AC-00422", "AC-00422", "Starter plan", "Churn risk", [field("Plan", "Starter")]),
      root("AC-00423", "AC-00423", "Enterprise plan", "Annual renewal", [field("Plan", "Enterprise")]),
      child(1, "US-01934", "Account", "AC-00421", "Admin", [field("Joined", "Oct 12, 2026")], "Oct 12, 2026"),
      child(1, "US-01937", "Account", "AC-00421", "Member", [field("Joined", "Oct 26, 2026")], "Oct 26, 2026"),
      child(1, "US-01935", "Account", "AC-00422", "Admin", [field("Joined", "Oct 13, 2026")], "Oct 13, 2026"),
      child(1, "US-01936", "Account", "AC-00423", "Admin", [field("Joined", "Oct 14, 2026")], "Oct 14, 2026"),
      child(1, "US-01938", "Account", "AC-00423", "Member", [field("Joined", "Oct 20, 2026")], "Oct 20, 2026"),
      child(2, "SB-00831", "User", "US-01934", "Team · monthly", [field("Seats", "2")]),
      child(2, "SB-00832", "User", "US-01935", "Starter · cancelled", [field("Seats", "1")]),
      child(2, "SB-00833", "User", "US-01936", "Enterprise · annual", [field("Seats", "2")]),
      child(3, "IN-00611", "Subscription", "SB-00831", "Paid", [field("Amount", "$240.00")]),
      child(3, "IN-00612", "Subscription", "SB-00832", "Past due", [field("Amount", "$29.00")]),
      child(3, "IN-00613", "Subscription", "SB-00833", "Paid", [field("Amount", "$14,400.00")]),
    ],
  },
];

export const defaultIndustry = industries[0];

/** Root record plus every record that descends from it. */
export function linkedRecords(industry: Industry, rootId: string): SampleRecord[] {
  const ids = new Set([rootId]);
  for (let level = 1; level <= 3; level += 1) {
    industry.records.filter((record) => record.level === level && record.parentId && ids.has(record.parentId)).forEach((record) => ids.add(record.id));
  }
  return industry.records.filter((record) => ids.has(record.id));
}

export function relationshipChecks(industry: Industry) {
  const byId = new Map(industry.records.map((record) => [record.id, record]));
  const references = [1, 2, 3].map((level) => {
    const rows = industry.records.filter((record) => record.level === level);
    return { label: `${industry.entities[level]} references`, pass: rows.every((record) => record.parentId !== undefined && byId.has(record.parentId)) };
  });
  return [...references, { label: "Unique record IDs", pass: byId.size === industry.records.length }];
}
