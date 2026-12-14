"""Symbol renames and sectors, shared by the Streamlit app (utils/) and the command-line tool."""

RENAME_MAP = {
    'MUNDRAPORT': 'ADANIPORTS', 'HINDLEVER': 'HINDUNILVR', 'HEROHONDA': 'HEROMOTOCO',
    'INFOSYSTCH': 'INFY', 'TELCO': 'TATAMOTORS', 'TISCO': 'TATASTEEL',
    'UTIBANK': 'AXISBANK', 'KOTAKMAH': 'KOTAKBANK', 'BAJAUTOFIN': 'BAJAJFINSV',
    'JSWSTL': 'JSWSTEEL', 'SSLT': 'VEDL', 'SESAGOA': 'VEDL',
    'BHARTI': 'BHARTIARTL', 'ZEETELE': 'ZEEL', 'UNIPHOS': 'UPL',
    'HINDALC0': 'HINDALCO', 'M&M': 'MM',
}

SECTOR_MAP = {
    'HDFCBANK': 'Banking', 'ICICIBANK': 'Banking', 'KOTAKBANK': 'Banking',
    'AXISBANK': 'Banking', 'SBIN': 'Banking', 'INDUSINDBK': 'Banking',
    'BAJFINANCE': 'Financial Services', 'BAJAJFINSV': 'Financial Services', 'HDFC': 'Financial Services',
    'TCS': 'Information Technology', 'INFY': 'Information Technology', 'HCLTECH': 'Information Technology',
    'WIPRO': 'Information Technology', 'TECHM': 'Information Technology',
    'RELIANCE': 'Energy', 'ONGC': 'Energy', 'BPCL': 'Energy', 'IOC': 'Energy',
    'GAIL': 'Energy', 'COALINDIA': 'Energy', 'NTPC': 'Energy', 'POWERGRID': 'Energy',
    'HINDUNILVR': 'FMCG', 'ITC': 'FMCG', 'BRITANNIA': 'FMCG', 'NESTLEIND': 'FMCG',
    'SUNPHARMA': 'Pharmaceuticals', 'DRREDDY': 'Pharmaceuticals', 'CIPLA': 'Pharmaceuticals',
    'MARUTI': 'Automobile', 'TATAMOTORS': 'Automobile', 'BAJAJ-AUTO': 'Automobile',
    'HEROMOTOCO': 'Automobile', 'EICHERMOT': 'Automobile',
    'TATASTEEL': 'Metals', 'HINDALCO': 'Metals', 'JSWSTEEL': 'Metals',
    'GRASIM': 'Metals', 'VEDL': 'Metals',
    'BHARTIARTL': 'Telecom', 'ZEEL': 'Telecom',
    'ADANIPORTS': 'Infrastructure',
    'ULTRACEMCO': 'Cement', 'SHREECEM': 'Cement',
    'ASIANPAINT': 'Consumer Goods', 'TITAN': 'Consumer Goods',
    'LT': 'Engineering',
    'UPL': 'Chemicals',
}


# Current NIFTY 50 tickers for `nifty50 fetch` (NSE symbol, without the .NS suffix). Constituents change twice a year:
# pass your own list with --symbols, or edit this one.
NIFTY50_TICKERS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA",
    "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO", "MAXHEALTH",
]
