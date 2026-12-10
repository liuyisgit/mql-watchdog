"""The rules the watchdog applies.

Every rule lives here in plain values so a person can read and change it
without touching the engine. Where a value comes from the data package README,
the comment says so.
"""

from datetime import timedelta

# --- What counts as a qualifying form --------------------------------------
# README: a qualifying form is a demo request, contact us, partner request,
# gated content, webinar registration or newsletter sign-up.
# Match on what the form is (its name or page), never on its ID. Form IDs
# change when a website is rebuilt; names and pages usually don't.
FORM_TYPES_BY_NAME = {
    "Request a demo": "demo_request",
    "Contact us": "contact_us",
    "Partner request": "partner_request",
    "Webinar registration": "webinar",
    "Newsletter sign-up": "newsletter",
}
GATED_NAME_PREFIX = "Gated:"
FORM_TYPES_BY_PAGE = {
    "/demo": "demo_request",
    "/contact": "contact_us",
    "/partners": "partner_request",
    "/webinars": "webinar",
    "/newsletter": "newsletter",
}
GATED_PAGE_PREFIX = "/resources/"

QUALIFYING_TYPES = {
    "demo_request", "contact_us", "partner_request",
    "gated_content", "webinar", "newsletter",
}
HIGH_INTENT_TYPES = {"demo_request", "contact_us", "partner_request"}

FORM_TYPE_LABELS = {
    "demo_request": "Demo request",
    "contact_us": "Contact us",
    "partner_request": "Partner request",
    "gated_content": "Gated content",
    "webinar": "Webinar",
    "newsletter": "Newsletter",
    "list_import": "Badge scan (list import)",
    "other": "Other",
}

# --- Response windows (README) ---------------------------------------------
# Demo and partner requests are hand-raisers with a 24-hour expectation.
# Every other MQL has 5 business days.
HAND_RAISER_TYPES = {"demo_request", "partner_request"}
HAND_RAISER_WINDOW = timedelta(hours=24)
DEFAULT_WINDOW_BUSINESS_DAYS = 5

# Nudge the owner when this share of the window has passed with no contact.
NUDGE_AT_FRACTION = 0.5

# --- How long to wait before calling a step missing ------------------------
# In the data, an MQL is created the moment the form is submitted, routed 40
# seconds later and alerted 80 seconds after that. Ten minutes is generous.
MISSING_MQL_GRACE = timedelta(minutes=10)
MISSING_ALERT_GRACE = timedelta(minutes=10)

# A repeat fill from someone with an MQL this recent is a duplicate, not a miss.
DUPLICATE_MQL_LOOKBACK = timedelta(days=30)

# --- What counts as worked ---------------------------------------------------
# A seller (AD or AE) logged a call, email or meeting with the person inside
# the window. A task is a to-do, not contact, so it doesn't count.
WORKED_ACTIVITY_TYPES = {"call", "email", "meeting"}
SELLER_ROLES = {"AD", "AE"}

# --- Owners and channels ------------------------------------------------------
UNASSIGNED_OWNER = "SYS-QUEUE"
UNASSIGNED_CHANNEL = "#mql-unassigned"
REGIONS = ["NA", "EMEA", "APAC", "LATAM"]
# How many days of recent assignments to count when picking the least-loaded AD.
LOAD_BALANCE_DAYS = 30

# Existing customers: "notify_ae" keeps today's AD routing and tells the AE
# who owns the account. "route_to_ae" would send the lead to the AE instead.
CUSTOMER_POLICY = "notify_ae"

PERSONAL_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com",
    "me.com", "proton.me", "protonmail.com", "aol.com", "live.com",
}

# Used only for countries the account data doesn't already place.
COUNTRY_REGION_FALLBACK = {
    "United States": "NA", "Canada": "NA",
    "United Kingdom": "EMEA", "Ireland": "EMEA", "France": "EMEA",
    "Germany": "EMEA", "Netherlands": "EMEA", "Switzerland": "EMEA",
    "Spain": "EMEA", "Italy": "EMEA", "United Arab Emirates": "EMEA",
    "Saudi Arabia": "EMEA", "Israel": "EMEA", "South Africa": "EMEA",
    "India": "APAC", "Japan": "APAC", "Singapore": "APAC", "Australia": "APAC",
    "Hong Kong": "APAC", "South Korea": "APAC", "New Zealand": "APAC",
    "Mexico": "LATAM", "Brazil": "LATAM", "Argentina": "LATAM",
    "Colombia": "LATAM", "Chile": "LATAM", "Peru": "LATAM",
}

# --- When a pattern becomes an incident ---------------------------------------
# Unassigned queue: at least this many form MQLs in 7 days, and at least this
# many times the weekly average of the 8 weeks before.
UNASSIGNED_SPIKE_MIN = 5
UNASSIGNED_SPIKE_RATIO = 3.0
# A form type is being ignored when this many alerted MQLs in a row passed
# their deadline with no seller contact.
IGNORED_RUN_LENGTH = 20

# --- Who hears about what ------------------------------------------------------
# The data has no sales managers, so escalations name the role.
ESCALATION_TARGET = "regional sales manager"
OPS_CHANNEL = "#mql-ops"
