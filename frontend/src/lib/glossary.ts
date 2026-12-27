export interface GlossaryEntry {
  term: string;
  plain: string;
}

/**
 * Plain-English explanations for technical terms shown across BitStockz.
 * Used by TermTip so beginners can tap, hover, or focus any term to learn it.
 */
export const GLOSSARY: Record<string, GlossaryEntry> = {
  stop_loss: {
    term: "Stop-loss",
    plain: "The price where you exit a trade to limit your loss if the stock moves against you.",
  },
  drawdown: {
    term: "Drawdown",
    plain: "How far the paper-test balance has fallen from its highest point so far. Smaller is calmer.",
  },
  nifty500: {
    term: "Nifty 500",
    plain: "An index of 500 large, mid, and small Indian companies on NSE. Used to track the broad market.",
  },
  sma200: {
    term: "200-day average (SMA 200)",
    plain: "The average closing price over the last 200 trading days. Above it usually means an uptrend.",
  },
  sma50: {
    term: "50-day average (SMA 50)",
    plain: "The average closing price over the last 50 trading days. Shows the medium-term trend.",
  },
  relative_strength: {
    term: "Relative strength",
    plain: "Compares how strongly a stock has moved compared to other stocks over the same lookback period.",
  },
  rebalance: {
    term: "Rebalance",
    plain: "The scheduled check where the strategy reviews rankings and updates which stocks it holds.",
  },
  next_bar_open: {
    term: "Next-day open",
    plain: "Paper orders are priced at the opening price of the next trading day, not yesterday's close.",
  },
  delivery_costs: {
    term: "Delivery costs",
    plain: "Estimated Indian taxes, brokerage, STT, and stamp duty for buying and holding shares across days.",
  },
  vix: {
    term: "India VIX",
    plain: "The market fear gauge. Low values (< 15) mean calm prices; high values (> 20) mean bigger swings.",
  },
  breadth: {
    term: "Rising stocks (breadth)",
    plain: "The percentage of scanned stocks trading higher today. Above 60% means wide buying strength.",
  },
  provisional: {
    term: "PROVISIONAL",
    plain: "Still being tested forward with fake paper money. Not approved for real trading or promotion.",
  },
  paper_test: {
    term: "Paper test",
    plain: "A simulated test using virtual money and real market dates to see how rules behave without risking cash.",
  },
  auto_trading_off: {
    term: "Auto-trading OFF",
    plain: "This app never places real orders with a broker. It is strictly for personal research.",
  },
};
