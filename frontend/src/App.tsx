import React from 'react';
import { AnimatePresence, MotionConfig, motion } from 'framer-motion';
import { AlertCircle, X } from 'lucide-react';
import { SceneMindProvider, useSceneMind } from './context/SceneMindContext';
import { Sidebar } from './components/layout/Sidebar';
import { DashboardPage } from './pages/DashboardPage';
import { UploadAnalyzePage, VideoLibraryPage } from './pages/UploadAndLibraryPages';
import {
  F01TimelinePage,
  F02MultiEventPage,
  F03SequencePage,
  F04F05TrackingPage,
  F06EventObjectPage,
  F07ChainQaPage,
  F08ReplayPage,
  F09InteractiveGraphPage,
} from './pages/VideoIntelligencePages';
import { F10HdeapPage, F11MarsPage } from './pages/HdeapAndMarsPages';
import { F13EvidenceRagPage } from './pages/F13EvidenceRagPage';
import {
  AnalysisReportsPage,
  EvidenceReviewPage,
  SystemSettingsPage,
} from './pages/EvidenceAndSystemPages';
import { ChatbotPanel } from './components/chatbot/ChatbotPanel';

const MainWorkspace: React.FC = () => {
  const { activeNav, lastError, clearError } = useSceneMind();

  const renderPage = () => {
    switch (activeNav) {
      case 'dashboard':
        return <DashboardPage />;
      case 'library':
        return <VideoLibraryPage />;
      case 'upload':
        return <UploadAnalyzePage />;
      case 'f01_timeline':
        return <F01TimelinePage />;
      case 'f02_multi_event':
        return <F02MultiEventPage />;
      case 'f03_sequence':
        return <F03SequencePage />;
      case 'f04_f05_tracking':
        return <F04F05TrackingPage />;
      case 'f06_event_object':
        return <F06EventObjectPage />;
      case 'f07_chain_qa':
        return <F07ChainQaPage />;
      case 'f08_replay':
        return <F08ReplayPage />;
      case 'f09_graph':
        return <F09InteractiveGraphPage />;
      case 'f10_hdeap':
        return <F10HdeapPage />;
      case 'f11_mars':
        return <F11MarsPage />;
      case 'f13_evidence_rag':
        return <F13EvidenceRagPage />;
      case 'evidence_review':
        return <EvidenceReviewPage />;
      case 'f12_chatbot':
        return (
          <div className="max-w-4xl mx-auto">
            <ChatbotPanel fullHeight />
          </div>
        );
      case 'reports':
        return <AnalysisReportsPage />;
      case 'settings':
        return <SystemSettingsPage />;
      default:
        return <DashboardPage />;
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#07111F] smx-grid-bg text-slate-100">
      <Sidebar />

      <main className="relative flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Global Error Toast */}
        <AnimatePresence>
          {lastError && (
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              className="mx-4 mt-3 flex items-center justify-between gap-2 rounded-xl bg-red-500/15 border border-red-500/45 px-4 py-2 text-xs text-red-200 shadow-lg z-30"
            >
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="h-4 w-4 text-[#EF4444] shrink-0" />
                <span className="truncate">{lastError}</span>
              </div>
              <button
                onClick={clearError}
                aria-label="Dismiss error"
                className="text-red-300 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Scrollable Active Workspace with Smooth Animated Transitions */}
        <div className="flex-1 overflow-y-auto p-3.5 md:p-4">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeNav}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              className="h-full"
            >
              {renderPage()}
            </motion.div>
          </AnimatePresence>
        </div>
      </main>
    </div>
  );
};

export const App: React.FC = () => (
  <MotionConfig reducedMotion="user">
    <SceneMindProvider>
      <MainWorkspace />
    </SceneMindProvider>
  </MotionConfig>
);

export default App;
