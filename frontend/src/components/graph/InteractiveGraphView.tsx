import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  addEdge,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import {
  CheckCircle2,
  History,
  Plus,
  Redo2,
  Search,
  ShieldAlert,
  Trash2,
  Undo2,
} from 'lucide-react';
import { useSceneMind } from '../../context/SceneMindContext';
import { formatSpan } from '../../utils/normalizers';
import type { GraphEdgeData, GraphNodeData } from '../../types/scenemindx';

interface GraphSnapshot {
  nodes: Node[];
  edges: Edge[];
  label: string;
  timestamp: string;
}

function nodePalette(type?: string): { border: string; bg: string; glow: string; badge: string } {
  const t = (type || '').toLowerCase();
  if (t.includes('actor') || t.includes('person'))
    return { border: '#00C8FF', bg: '#0A253B', glow: 'rgba(0,200,255,0.42)', badge: 'PERSON' };
  if (t.includes('object') || t.includes('track'))
    return { border: '#A855F7', bg: '#22123A', glow: 'rgba(168,85,247,0.40)', badge: t.toUpperCase() };
  if (t.includes('evidence'))
    return { border: '#F59E0B', bg: '#2A1D0A', glow: 'rgba(245,158,11,0.38)', badge: 'EVIDENCE' };
  return { border: '#2585FF', bg: '#0E2242', glow: 'rgba(37,133,255,0.40)', badge: 'EVENT' };
}

function buildFlowElements(
  rawNodes: GraphNodeData[],
  rawEdges: GraphEdgeData[],
  selectedNodeId: string | null
): { nodes: Node[]; edges: Edge[] } {
  // Group nodes cleanly by type into horizontal lanes so graph is immediately legible!
  const lanes: Record<string, GraphNodeData[]> = { event: [], actor: [], object: [], other: [] };
  for (const n of rawNodes) {
    const t = (n.node_type || 'event').toLowerCase();
    if (t.includes('event')) lanes.event.push(n);
    else if (t.includes('actor') || t.includes('person')) lanes.actor.push(n);
    else if (t.includes('object') || t.includes('track')) lanes.object.push(n);
    else lanes.other.push(n);
  }

  const orderedLanes = [lanes.event, lanes.actor, lanes.object, lanes.other].filter((l) => l.length > 0);
  const nodes: Node[] = [];
  orderedLanes.forEach((lane, rowIdx) => {
    lane.forEach((n, colIdx) => {
      const c = nodePalette(n.node_type);
      const isSel = selectedNodeId === n.id;
      nodes.push({
        id: n.id,
        position: { x: 40 + colIdx * 230, y: 30 + rowIdx * 135 },
        data: {
          label: `${c.badge}: ${n.label || n.id}`,
          raw: n,
        },
        style: {
          background: c.bg,
          color: '#f8fafc',
          border: `${isSel ? 2.5 : 1.5}px solid ${isSel ? '#ffffff' : c.border}`,
          boxShadow: isSel ? `0 0 26px ${c.border}` : `0 0 16px ${c.glow}`,
          borderRadius: 12,
          padding: '10px 14px',
          fontSize: 11,
          fontWeight: 600,
          minWidth: 165,
          maxWidth: 210,
          textAlign: 'center',
        },
      });
    });
  });

  const nodeIds = new Set(nodes.map((n) => n.id));
  const edges: Edge[] = rawEdges
    .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
    .map((e, idx) => {
      const rel = e.relation.toUpperCase();
      const stroke =
        rel === 'CONTRADICTS'
          ? '#EF4444'
          : rel === 'SUPPORTS'
          ? '#10B981'
          : rel.includes('TRACK') || rel.includes('PARTICIPAT')
          ? '#A855F7'
          : '#00C8FF';
      return {
        id: `e_${idx}_${e.source}_${e.target}`,
        source: e.source,
        target: e.target,
        label: rel,
        animated: true,
        data: { raw: e },
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke },
        style: { stroke, strokeWidth: 2 },
        labelStyle: { fill: '#e0f2fe', fontSize: 9, fontWeight: 700 },
        labelBgStyle: { fill: '#07111F', fillOpacity: 0.92 },
      };
    });

  return { nodes, edges };
}

function detectTemporalCycles(edges: Edge[]): boolean {
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    if (String(e.label || '').toUpperCase() === 'BEFORE') {
      adj.set(e.source, [...(adj.get(e.source) || []), e.target]);
    }
  }
  const visited = new Set<string>();
  const stack = new Set<string>();
  const dfs = (u: string): boolean => {
    visited.add(u);
    stack.add(u);
    for (const v of adj.get(u) || []) {
      if (!visited.has(v) && dfs(v)) return true;
      if (stack.has(v)) return true;
    }
    stack.delete(u);
    return false;
  };
  for (const k of adj.keys()) {
    if (!visited.has(k) && dfs(k)) return true;
  }
  return false;
}

export const InteractiveGraphView: React.FC<{ interactive?: boolean; heightClass?: string }> = ({
  interactive = false,
  heightClass = 'h-[260px]',
}) => {
  const {
    unifiedGraph,
    selectedGraphNodeId,
    setSelectedGraphNodeId,
    requestSeek,
    requestExplanation,
  } = useSceneMind();

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [history, setHistory] = useState<GraphSnapshot[]>([]);
  const [historyIdx, setHistoryIdx] = useState(-1);
  const [newEdgeLabel, setNewEdgeLabel] = useState('BEFORE');
  const [searchQuery, setSearchQuery] = useState('');
  const [relFilter, setRelFilter] = useState('ALL');
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const filteredRaw = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const nList = q
      ? unifiedGraph.nodes.filter(
          (n) =>
            n.id.toLowerCase().includes(q) ||
            (n.label || '').toLowerCase().includes(q) ||
            (n.node_type || '').toLowerCase().includes(q)
        )
      : unifiedGraph.nodes;
    const eList =
      relFilter === 'ALL'
        ? unifiedGraph.edges
        : unifiedGraph.edges.filter((e) => e.relation.toUpperCase() === relFilter);
    return { nodes: nList, edges: eList };
  }, [unifiedGraph, searchQuery, relFilter]);

  useEffect(() => {
    const built = buildFlowElements(filteredRaw.nodes, filteredRaw.edges, selectedGraphNodeId);
    setNodes(built.nodes);
    setEdges(built.edges);
    if (built.nodes.length > 0 && history.length === 0) {
      setHistory([
        {
          nodes: built.nodes,
          edges: built.edges,
          label: 'Initial Backend UnifiedEventObjectGraph',
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
      setHistoryIdx(0);
    }
  }, [filteredRaw, selectedGraphNodeId, setNodes, setEdges]); // eslint-disable-line react-hooks/exhaustive-deps

  const pushHistory = useCallback(
    (nextNodes: Node[], nextEdges: Edge[], label: string) => {
      const snap: GraphSnapshot = {
        nodes: nextNodes,
        edges: nextEdges,
        label,
        timestamp: new Date().toLocaleTimeString(),
      };
      setHistory((prev) => [...prev.slice(0, historyIdx + 1), snap]);
      setHistoryIdx((idx) => idx + 1);
    },
    [historyIdx]
  );

  const onConnect = useCallback(
    (params: Connection) => {
      if (!interactive) return;
      const next = addEdge(
        {
          ...params,
          label: newEdgeLabel,
          animated: true,
          markerEnd: { type: MarkerType.ArrowClosed, color: '#00C8FF' },
          style: { stroke: '#00C8FF', strokeWidth: 2 },
          labelStyle: { fill: '#e0f2fe', fontSize: 9, fontWeight: 700 },
          labelBgStyle: { fill: '#07111F', fillOpacity: 0.92 },
        },
        edges
      );
      setEdges(next);
      pushHistory(nodes, next, `Added edge ${params.source} -[${newEdgeLabel}]-> ${params.target}`);
    },
    [interactive, newEdgeLabel, edges, nodes, setEdges, pushHistory]
  );

  const removeSelectedEdge = () => {
    if (!selectedEdgeId) return;
    const next = edges.filter((e) => e.id !== selectedEdgeId);
    setEdges(next);
    setSelectedEdgeId(null);
    pushHistory(nodes, next, `Removed edge ${selectedEdgeId}`);
  };

  const undo = () => {
    if (historyIdx <= 0) return;
    const prev = history[historyIdx - 1];
    setNodes(prev.nodes);
    setEdges(prev.edges);
    setHistoryIdx(historyIdx - 1);
  };

  const redo = () => {
    if (historyIdx < 0 || historyIdx >= history.length - 1) return;
    const next = history[historyIdx + 1];
    setNodes(next.nodes);
    setEdges(next.edges);
    setHistoryIdx(historyIdx + 1);
  };

  const addCustomNode = () => {
    const id = `analyst_node_${nodes.length + 1}`;
    const created: Node = {
      id,
      position: { x: 80 + (nodes.length % 4) * 180, y: 60 + Math.floor(nodes.length / 4) * 100 },
      data: { label: `EVENT: Analyst Note #${nodes.length + 1}`, raw: { id, node_type: 'event', label: `Analyst Note #${nodes.length + 1}` } },
      style: {
        background: '#0E2242',
        color: '#f8fafc',
        border: '1.5px dashed #00C8FF',
        borderRadius: 12,
        padding: '10px 14px',
        fontSize: 11,
        fontWeight: 600,
      },
    };
    const nextNodes = [...nodes, created];
    setNodes(nextNodes);
    pushHistory(nextNodes, edges, `Added analyst node ${id}`);
  };

  const hasCycle = detectTemporalCycles(edges);
  const selectedRawNode = unifiedGraph.nodes.find((n) => n.id === selectedGraphNodeId);
  const selectedFlowEdge = edges.find((e) => e.id === selectedEdgeId);
  const availableRelations = useMemo(
    () => Array.from(new Set(unifiedGraph.edges.map((e) => e.relation.toUpperCase()))),
    [unifiedGraph.edges]
  );

  if (unifiedGraph.nodes.length === 0) {
    return (
      <div
        className={`${heightClass} flex flex-col items-center justify-center rounded-xl bg-[#060E1A] border border-cyan-500/15 p-5 text-center`}
      >
        <div className="text-xs font-semibold text-slate-300">
          Graph Data Not Yet Available
        </div>
        <p className="mt-1.5 text-[11px] text-slate-500 max-w-xs leading-relaxed">
          Run Full Analysis on a video to populate real Event, Person, Object, and Track nodes from{' '}
          <span className="font-mono-tech text-cyan-400">UnifiedEventObjectGraph</span>. No
          relationships are fabricated.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-2.5">
      {interactive && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#081322] border border-cyan-500/20 px-3 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search nodes..."
                className="rounded-lg bg-[#07111F] border border-cyan-500/25 pl-8 pr-2.5 py-1 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none w-36"
              />
            </div>

            <select
              value={relFilter}
              onChange={(e) => setRelFilter(e.target.value)}
              className="rounded-lg bg-[#102033] border border-cyan-500/25 px-2 py-1 text-xs text-cyan-100"
            >
              <option value="ALL">All Relations ({unifiedGraph.edges.length})</option>
              {availableRelations.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>

            <select
              value={newEdgeLabel}
              onChange={(e) => setNewEdgeLabel(e.target.value)}
              className="rounded-lg bg-[#102033] border border-cyan-500/25 px-2 py-1 text-xs text-cyan-100"
            >
              {['BEFORE', 'AFTER', 'OVERLAPS', 'TRACKED_AS', 'PRESENT_DURING_EVENT', 'SPATIALLY_ASSOCIATED', 'INTERACTION_CANDIDATE'].map(
                (rel) => (
                  <option key={rel} value={rel}>
                    Connect: {rel}
                  </option>
                )
              )}
            </select>

            <button
              onClick={addCustomNode}
              className="flex items-center gap-1 rounded-lg bg-[#102033] border border-cyan-500/30 px-2.5 py-1 text-xs text-cyan-200 hover:border-[#00C8FF]"
            >
              <Plus className="h-3.5 w-3.5" /> Add Node
            </button>
            {selectedEdgeId && (
              <button
                onClick={removeSelectedEdge}
                className="flex items-center gap-1 rounded-lg bg-red-500/15 border border-red-500/40 px-2.5 py-1 text-xs text-red-200"
              >
                <Trash2 className="h-3.5 w-3.5" /> Remove Edge
              </button>
            )}
            <button
              onClick={undo}
              disabled={historyIdx <= 0}
              className="flex items-center gap-1 rounded-lg bg-[#102033] border border-cyan-500/20 px-2 py-1 text-xs text-slate-200 disabled:opacity-35"
            >
              <Undo2 className="h-3.5 w-3.5" /> Undo
            </button>
            <button
              onClick={redo}
              disabled={historyIdx >= history.length - 1}
              className="flex items-center gap-1 rounded-lg bg-[#102033] border border-cyan-500/20 px-2 py-1 text-xs text-slate-200 disabled:opacity-35"
            >
              <Redo2 className="h-3.5 w-3.5" /> Redo
            </button>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {hasCycle ? (
              <span className="inline-flex items-center gap-1 rounded-md bg-red-500/15 border border-red-500/40 px-2 py-0.5 text-red-300">
                <ShieldAlert className="h-3.5 w-3.5" /> Temporal Cycle Detected
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 border border-emerald-500/40 px-2 py-0.5 text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" /> Acyclic ({nodes.length}N · {edges.length}E)
              </span>
            )}
            <span className="inline-flex items-center gap-1 font-mono-tech text-[11px] text-slate-400">
              <History className="h-3.5 w-3.5" /> v{Math.max(1, historyIdx + 1)}/{Math.max(1, history.length)}
            </span>
          </div>
        </div>
      )}

      <div className={`${heightClass} w-full rounded-xl overflow-hidden border border-cyan-500/25`}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={interactive ? onNodesChange : undefined}
          onEdgesChange={interactive ? onEdgesChange : undefined}
          onConnect={onConnect}
          onNodeClick={(_, n) => {
            setSelectedGraphNodeId(n.id);
            setSelectedEdgeId(null);
            const raw = unifiedGraph.nodes.find((rn) => rn.id === n.id);
            if (raw && typeof raw.start_sec === 'number') requestSeek(raw.start_sec);
            if (raw?.node_type === 'event') void requestExplanation({ focusEventId: raw.id });
            else if (raw?.node_type === 'track') void requestExplanation({ focusTrackId: raw.id });
          }}
          onEdgeClick={(_, e) => setSelectedEdgeId(e.id)}
          fitView
        >
          <Background color="#1e3a5f" gap={20} size={1} />
          {interactive && <Controls />}
          {interactive && <MiniMap nodeColor="#00C8FF" />}
        </ReactFlow>
      </div>

      {/* Expandable Node / Edge Inspector */}
      {interactive && (selectedRawNode || selectedFlowEdge) && (
        <div className="rounded-xl bg-[#081322] border border-cyan-500/25 p-3.5 text-xs space-y-1.5">
          {selectedRawNode && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="rounded bg-[#00C8FF]/20 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-cyan-200 mr-2">
                  {(selectedRawNode.node_type || 'node').toUpperCase()}
                </span>
                <strong className="text-white">{selectedRawNode.label}</strong>{' '}
                <span className="font-mono-tech text-slate-400">({selectedRawNode.id})</span>
              </div>
              <span className="font-mono-tech text-[11px] text-cyan-300">
                {formatSpan(selectedRawNode.start_sec, selectedRawNode.end_sec)}
              </span>
            </div>
          )}
          {selectedFlowEdge && (
            <div className="flex flex-wrap items-center justify-between gap-2 text-cyan-100">
              <span>
                Edge: <strong className="font-mono-tech">{selectedFlowEdge.source}</strong> —[
                <strong className="text-[#00C8FF]">{String(selectedFlowEdge.label)}</strong>]→{' '}
                <strong className="font-mono-tech">{selectedFlowEdge.target}</strong>
              </span>
              <span className="font-mono-tech text-[10px] text-slate-400">
                Candidate (unverified) · Local graph edit session
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
