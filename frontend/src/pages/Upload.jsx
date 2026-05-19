import { useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { Link } from 'react-router-dom';
import './Upload.css';

function Segmented({ value, onChange, options }) {
  return (
    <div className="segmented" role="tablist" aria-label="Input mode">
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          className={`seg-btn ${value === opt.value ? 'is-active' : ''}`}
          onClick={() => onChange(opt.value)}
          role="tab"
          aria-selected={value === opt.value}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

function FileDrop({ accept, file, onPick }) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  function openPicker() {
    inputRef.current?.click();
  }

  function handleFiles(files) {
    const next = files?.[0];
    if (!next) return;
    onPick(next);
  }

  return (
    <div
      className={`dropzone ${isDragging ? 'is-dragging' : ''} ${file ? 'has-file' : ''}`}
      onDrop={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setIsDragging(false);
        handleFiles(e.dataTransfer.files);
      }}
      onDragOver={(e) => {
        e.preventDefault();
        e.stopPropagation();
      }}
      onDragEnter={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setIsDragging(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setIsDragging(false);
      }}
      role="button"
      tabIndex={0}
      onClick={openPicker}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') openPicker();
      }}
    >
      <input
        ref={inputRef}
        className="file-input"
        type="file"
        accept={accept}
        onChange={(e) => handleFiles(e.target.files)}
      />

      {!file ? (
        <>
          <div className="dz-title">Drag & drop your file</div>
          <div className="dz-desc">or click to browse</div>
        </>
      ) : (
        <>
          <div className="dz-title">Selected</div>
          <div className="file-pill" title={file.name}>
            <span className="file-pill-name">{file.name}</span>
            <span className="file-pill-meta">{Math.max(1, Math.round(file.size / 1024))} KB</span>
          </div>
        </>
      )}
    </div>
  );
}

function UploadCard({
  title,
  subtitle,
  icon,
  accept,
  file,
  onFilePick,
  onFileClear,
  text,
  onTextChange,
}) {
  const [mode, setMode] = useState(file ? 'file' : text ? 'text' : 'file');
  const acceptLabel = useMemo(() => {
    return accept
      .split(',')
      .map((t) => t.trim().replace('.', '').toUpperCase())
      .join(' / ');
  }, [accept]);

  const hasAny = Boolean(file || (text && text.trim().length > 0));

  return (
    <motion.div
      className="card"
      whileHover={{ y: -5 }}
      transition={{ duration: 0.18, ease: 'easeOut' }}
    >
      <div className="card-head">
        <div className="card-left">
          <div className="icon" aria-hidden="true">
            {icon}
          </div>
          <div className="titles">
            <div className="title">{title}</div>
            <div className="subtitle">{subtitle}</div>
          </div>
        </div>
        <div className="chip" aria-label={`Allowed: ${acceptLabel}`}>{acceptLabel}</div>
      </div>

      <div className="card-body">
        <Segmented
          value={mode}
          onChange={setMode}
          options={[
            { value: 'file', label: 'Upload file' },
            { value: 'text', label: 'Paste text' },
          ]}
        />

        {mode === 'file' ? (
          <>
            <FileDrop accept={accept} file={file} onPick={onFilePick} />
            <div className="row">
              <button className="btn btn-secondary" type="button" onClick={() => onFilePick(null)} hidden />
              <button className="btn btn-ghost" type="button" onClick={onFileClear} disabled={!file}>
                Clear file
              </button>
            </div>
          </>
        ) : (
          <>
            <textarea
              className="textarea"
              value={text}
              onChange={(e) => onTextChange(e.target.value)}
              placeholder="Paste content here..."
              rows={7}
            />
            <div className="row">
              <div className="helper">Tip: You can paste plain text from a PDF too.</div>
              <button
                className="btn btn-ghost"
                type="button"
                onClick={() => onTextChange('')}
                disabled={!text || text.trim().length === 0}
              >
                Clear text
              </button>
            </div>
          </>
        )}
      </div>

      <div className="card-foot">
        <div className={`status ${hasAny ? 'is-on' : ''}`}>{hasAny ? 'Input added' : 'No input yet'}</div>
      </div>
    </motion.div>
  );
}

const ResumeIcon = (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M7 3h7l3 3v15a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z" stroke="currentColor" strokeWidth="1.7" />
    <path d="M14 3v4a1 1 0 0 0 1 1h4" stroke="currentColor" strokeWidth="1.7" />
    <path d="M8 12h8M8 16h8" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
  </svg>
);

const JDIcon = (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M9 6h11M9 10h11M9 14h7" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
    <path d="M5.5 7.2l1 1 2-2.2" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M5.5 11.2l1 1 2-2.2" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M5.5 15.2l1 1 2-2.2" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M4 4a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4Z" stroke="currentColor" strokeWidth="1.7" opacity="0.35" />
  </svg>
);

export default function Upload() {
  const [resumeFile, setResumeFile] = useState(null);
  const [jobFile, setJobFile] = useState(null);
  const [resumeText, setResumeText] = useState('');
  const [jobText, setJobText] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState('');
  const [analysisResult, setAnalysisResult] = useState(null);

  // Load persisted analysis result from localStorage on mount
  useEffect(() => {
    const savedAnalysis = localStorage.getItem('resumeAnalysisData');
    if (savedAnalysis) {
      try {
        const parsed = JSON.parse(savedAnalysis);
        setAnalysisResult(parsed);
      } catch (e) {
        console.error('Failed to parse saved analysis:', e);
      }
    }
  }, []);

  const hasResume = Boolean(resumeFile || resumeText.trim().length > 0);
  const hasJob = Boolean(jobFile || jobText.trim().length > 0);
  const canAnalyze = hasResume && hasJob;

  async function handleAnalyze() {
    if (!canAnalyze || isAnalyzing) return;
    setIsAnalyzing(true);
    setAnalysisError('');
    setAnalysisResult(null);

    try {
      const apiBase = import.meta.env.VITE_API_BASE || 'http://localhost:8000';
      const form = new FormData();

      if (resumeFile) form.append('resume_file', resumeFile);
      else form.append('resume_text', resumeText);

      if (jobFile) form.append('job_description_file', jobFile);
      else form.append('job_description_text', jobText);

      const resp = await fetch(`${apiBase}/analyze`, {
        method: 'POST',
        body: form,
      });

      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data?.error) {
        throw new Error(data?.error || `Request failed (${resp.status})`);
      }

      setAnalysisResult(data);
      // Persist analysis result to localStorage
      localStorage.setItem('resumeAnalysisData', JSON.stringify(data));
    } catch (e) {
      setAnalysisError(e?.message || 'Failed to analyze');
    } finally {
      setIsAnalyzing(false);
    }
  }

  function handleClearAnalysis() {
    setAnalysisResult(null);
    setAnalysisError('');
    localStorage.removeItem('resumeAnalysisData');
  }

  return (
    <div className="page">
      <header className="topbar">
        <div className="container topbar-inner">
          <Link className="brand" to="/">
            <span className="brand-dot" aria-hidden="true" />
            AI Resume Screening Portal
          </Link>
          <div className="topbar-right">
            <Link to="/upload" className="nav-btn nav-btn-active">
              Analyze
            </Link>
            <Link to="/chat" className="nav-btn">
              Chat
            </Link>
          </div>
        </div>
      </header>

      <section className="hero">
        <div className="container">
          <div className="head">
            <div>
              <div className="eyebrow">Upload</div>
              <h1 className="h1">Add Resume & Job Description</h1>
              <p className="sub">
                Upload a file or paste content. Nothing is sent anywhere yet—this is UI-only.
              </p>
            </div>
          </div>

          <div className="grid">
            <UploadCard
              title="Resume"
              subtitle="Candidate resume"
              icon={ResumeIcon}
              accept=".pdf,.txt"
              file={resumeFile}
              onFilePick={(f) => {
                if (f) {
                  setResumeFile(f);
                  setResumeText('');
                }
              }}
              onFileClear={() => setResumeFile(null)}
              text={resumeText}
              onTextChange={(t) => {
                setResumeText(t);
                if (t.trim().length > 0) setResumeFile(null);
              }}
            />

            <UploadCard
              title="Job Description"
              subtitle="Role requirements"
              icon={JDIcon}
              accept=".pdf,.txt"
              file={jobFile}
              onFilePick={(f) => {
                if (f) {
                  setJobFile(f);
                  setJobText('');
                }
              }}
              onFileClear={() => setJobFile(null)}
              text={jobText}
              onTextChange={(t) => {
                setJobText(t);
                if (t.trim().length > 0) setJobFile(null);
              }}
            />
          </div>

          <div className="action">
            <motion.button
              className="btn btn-primary btn-large btn-glow"
              type="button"
              disabled={!canAnalyze || isAnalyzing}
              onClick={handleAnalyze}
              whileHover={canAnalyze && !isAnalyzing ? { y: -1 } : undefined}
              whileTap={canAnalyze && !isAnalyzing ? { scale: 0.99 } : undefined}
            >
              {isAnalyzing ? 'Analyzing…' : 'Analyze'}
            </motion.button>
            <div className="hint">{canAnalyze ? 'Ready to analyze.' : 'Add both Resume and Job Description.'}</div>

            {(analysisResult || analysisError) && (
              <div className="results" aria-live="polite">
                <div className="results-head">
                  <div className="results-title">Analysis Results</div>
                  {analysisResult && (
                    <button className="btn btn-ghost btn-sm" type="button" onClick={handleClearAnalysis}>
                      Clear Analysis
                    </button>
                  )}
                </div>

                {analysisError ? (
                  <div className="results-error">{analysisError}</div>
                ) : (
                  <>
                    <div className="score">
                      <div className="score-label">Match Score</div>
                      <div className="score-value">{analysisResult.match_score}%</div>
                    </div>

                    <div className="cols">
                      <div className="col">
                        <div className="col-title">✅ Strengths</div>
                        <ul className="list">
                          {(analysisResult.strengths || []).map((s) => (
                            <li key={s}>{s}</li>
                          ))}
                          {(analysisResult.strengths || []).length === 0 && <li className="muted-li">No strengths detected yet.</li>}
                        </ul>
                      </div>
                      <div className="col">
                        <div className="col-title">❌ Gaps</div>
                        <ul className="list">
                          {(analysisResult.gaps || []).map((g) => (
                            <li key={g}>{g}</li>
                          ))}
                          {(analysisResult.gaps || []).length === 0 && <li className="muted-li">No gaps detected.</li>}
                        </ul>
                      </div>
                    </div>

                    <div className="insights">
                      <div className="col-title">🧠 Key Insights</div>
                      <div className="insight-grid">
                        {(analysisResult.key_insights || []).map((k, idx) => (
                          <div key={`${idx}-${k}`} className="insight">
                            {k}
                          </div>
                        ))}
                      </div>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      <footer className="footer">
        <div className="container footer-inner">
          <Link className="link" to="/">Back to start</Link>
        </div>
      </footer>
    </div>
  );
}
