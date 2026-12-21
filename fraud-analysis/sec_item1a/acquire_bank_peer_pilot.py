"""Acquire additional SEC 10-K filings for the banking peer pilot."""

import acquire


BANK_PEERS = {
    "Bank of America": "0000070858",
    "Wells Fargo": "0000072971",
}


if __name__ == "__main__":
    acquire.COMPANIES = BANK_PEERS
    acquire.main()