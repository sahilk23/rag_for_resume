import { motion } from 'framer-motion';
import { Link } from 'react-router-dom';
import './Landing.css';

export default function Landing() {
  return (
    <div className="page">
      <section className="hero">
        <div className="container hero-grid">
          <motion.div
            className="hero-copy"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, ease: 'easeOut' }}
          >
            <div className="badge">AI recruitment • Screening portal</div>
            <h1 className="hero-title">
              AI <span className="accent">Resume Screening</span> Portal
            </h1>
            <p className="hero-subtitle">
              Upload Resume and Job Description to begin intelligent candidate evaluation
            </p>

            <div className="hero-actions">
              <Link className="btn btn-primary btn-glow" to="/upload">
                Start Screening
              </Link>
              <a className="btn btn-secondary" href="#how">
                How it works
              </a>
            </div>

            <div className="hero-pills" aria-label="Highlights">
              <div className="pill">
                <div className="pill-title">Clean</div>
                <div className="pill-desc">Focused workflow</div>
              </div>
              <div className="pill">
                <div className="pill-title">Flexible</div>
                <div className="pill-desc">Upload or paste</div>
              </div>
              <div className="pill">
                <div className="pill-title">Private</div>
                <div className="pill-desc">Local state only</div>
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      <section id="how" className="section">
        <div className="container">
          <div className="section-head">
            <div className="eyebrow">How it works</div>
            <h2 className="section-title">Simple, recruiter-friendly flow</h2>
            <p className="section-subtitle">
              Start screening in seconds: add inputs, then run analysis when you’re ready.
            </p>
          </div>

          <div className="grid-3">
            <div className="feature">
              <div className="feature-kicker">Inputs</div>
              <div className="feature-title">Resume + Job Description</div>
              <div className="feature-desc">Upload PDF/TXT or paste the text directly.</div>
            </div>
            <div className="feature">
              <div className="feature-kicker">Control</div>
              <div className="feature-title">Clear, clean layout</div>
              <div className="feature-desc">Less clutter, higher contrast, better readability.</div>
            </div>
            <div className="feature">
              <div className="feature-kicker">Next</div>
              <div className="feature-title">Analyze button</div>
              <div className="feature-desc">Hook analysis logic later (no APIs in this phase).</div>
            </div>
          </div>
        </div>
      </section>

      <footer className="footer">
        <div className="container footer-inner">
          <div>
            <div className="footer-mark">resume-screening-rag</div>
            <div className="footer-sub">Visual-only phase • No backend integration</div>
          </div>
          <div className="footer-right">© {new Date().getFullYear()} AI Screening</div>
        </div>
      </footer>
    </div>
  );
}
