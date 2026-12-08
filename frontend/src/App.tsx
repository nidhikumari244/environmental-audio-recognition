import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { Client, handle_file } from '@gradio/client'
import './App.css'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')
const HF_SPACE_ID = (import.meta.env.VITE_HF_SPACE_ID ?? '').trim()
const MAX_FILE_SIZE = 25 * 1024 * 1024
const MAX_INVESTIGATION_FILES = 3
const MAX_RECORDING_SECONDS = 30
const RECORDING_SAMPLE_RATE = 32_000
type GradioClient = Awaited<ReturnType<typeof Client.connect>>
let gradioClient: Promise<GradioClient> | null = null

type DemoSample = {
  title: string
  category: string
  caption: string
  filename: string
  audio_url: string
  image_url: string | null
}

type FoldResult = {
  fold: number
  accuracy: number
  f1_macro: number
}

type Metrics = {
  mean_accuracy: number
  mean_f1_macro: number
  unique_test_samples: number
  test_samples_appear_once: boolean
  evaluation_protocol: string
  fold_results: FoldResult[]
}

type Prediction = {
  label: string
  confidence: number
  processed_seconds: number
  image_url: string | null
  top_predictions: { label: string; probability: number }[]
}

type Health = {
  status: string
  model: string
  model_bundle_available: boolean
}

type HistoryItem = {
  id: number
  filename: string
  label: string
  confidence: number
}

type InvestigationSegment = {
  index: number
  start_seconds: number
  end_seconds: number
  label: string
  confidence: number
  score_margin: number
  review_required: boolean
  top_predictions: { label: string; probability: number }[]
  audioset_predictions: { label: string; probability: number }[]
  sound_candidates: SoundCandidate[]
}

type SoundCandidate = {
  label: string
  probability: number
  source: string
  image_url: string | null
}

type DetectedSound = {
  label: string
  source: string
  start_seconds: number
  end_seconds: number
  average_confidence: number
  max_confidence: number
  window_count: number
  image_url: string | null
}

type InvestigationResult = {
  duration_seconds: number
  window_seconds: number
  segments: InvestigationSegment[]
  event_counts: {
    label: string
    source: string
    count: number
    average_confidence: number
  }[]
  detected_sounds: DetectedSound[]
  review_count: number
  summary: string
  recommendations: string[]
  agent_trace: { tool: string; detail: string }[]
  disclaimer: string
}

type InvestigationBatchResult = {
  file_count: number
  files: { filename: string; report: InvestigationResult }[]
  disclaimer: string
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseTopPredictions(value: unknown) {
  if (!Array.isArray(value)) {
    throw new Error('The PANNs Space returned invalid model scores.')
  }
  return value.map((item) => {
    if (
      !isRecord(item)
      || typeof item.label !== 'string'
      || typeof item.probability !== 'number'
    ) {
      throw new Error('The PANNs Space returned invalid model scores.')
    }
    return { label: item.label, probability: item.probability }
  })
}

function parseSoundCandidate(value: unknown): SoundCandidate {
  if (
    !isRecord(value)
    || typeof value.label !== 'string'
    || typeof value.probability !== 'number'
    || typeof value.source !== 'string'
    || (value.image_url !== null && typeof value.image_url !== 'string')
  ) {
    throw new Error('The audio service returned an invalid sound candidate.')
  }
  return {
    label: value.label,
    probability: value.probability,
    source: value.source,
    image_url: value.image_url,
  }
}

function parseGradioPrediction(data: unknown): Prediction {
  if (!Array.isArray(data) || !isRecord(data[0])) {
    throw new Error('The PANNs Space returned an invalid prediction.')
  }
  const result = data[0]
  if (
    typeof result.label !== 'string'
    || typeof result.confidence !== 'number'
    || typeof result.processed_seconds !== 'number'
    || (result.image_url !== null && typeof result.image_url !== 'string')
  ) {
    throw new Error('The PANNs Space returned an invalid prediction.')
  }
  return {
    label: result.label,
    confidence: result.confidence,
    processed_seconds: result.processed_seconds,
    image_url: result.image_url,
    top_predictions: parseTopPredictions(result.top_predictions),
  }
}

function parseInvestigationSegment(value: unknown): InvestigationSegment {
  if (
    !isRecord(value)
    || typeof value.index !== 'number'
    || typeof value.start_seconds !== 'number'
    || typeof value.end_seconds !== 'number'
    || typeof value.label !== 'string'
    || typeof value.confidence !== 'number'
    || typeof value.score_margin !== 'number'
    || typeof value.review_required !== 'boolean'
    || !Array.isArray(value.audioset_predictions)
    || !Array.isArray(value.sound_candidates)
  ) {
    throw new Error('The PANNs Space returned an invalid timeline segment.')
  }
  return {
    index: value.index,
    start_seconds: value.start_seconds,
    end_seconds: value.end_seconds,
    label: value.label,
    confidence: value.confidence,
    score_margin: value.score_margin,
    review_required: value.review_required,
    top_predictions: parseTopPredictions(value.top_predictions),
    audioset_predictions: parseTopPredictions(value.audioset_predictions),
    sound_candidates: value.sound_candidates.map(parseSoundCandidate),
  }
}

function parseEventCount(value: unknown): InvestigationResult['event_counts'][number] {
  if (
    !isRecord(value)
    || typeof value.label !== 'string'
    || typeof value.source !== 'string'
    || typeof value.count !== 'number'
    || typeof value.average_confidence !== 'number'
  ) {
    throw new Error('The PANNs Space returned invalid event counts.')
  }
  return {
    label: value.label,
    source: value.source,
    count: value.count,
    average_confidence: value.average_confidence,
  }
}

function parseDetectedSound(value: unknown): DetectedSound {
  if (
    !isRecord(value)
    || typeof value.label !== 'string'
    || typeof value.source !== 'string'
    || typeof value.start_seconds !== 'number'
    || typeof value.end_seconds !== 'number'
    || typeof value.average_confidence !== 'number'
    || typeof value.max_confidence !== 'number'
    || typeof value.window_count !== 'number'
    || (value.image_url !== null && typeof value.image_url !== 'string')
  ) {
    throw new Error('The audio service returned an invalid sound event.')
  }
  return {
    label: value.label,
    source: value.source,
    start_seconds: value.start_seconds,
    end_seconds: value.end_seconds,
    average_confidence: value.average_confidence,
    max_confidence: value.max_confidence,
    window_count: value.window_count,
    image_url: value.image_url,
  }
}

function parseAgentTrace(value: unknown): InvestigationResult['agent_trace'][number] {
  if (
    !isRecord(value)
    || typeof value.tool !== 'string'
    || typeof value.detail !== 'string'
  ) {
    throw new Error('The PANNs Space returned an invalid agent trace.')
  }
  return { tool: value.tool, detail: value.detail }
}

function parseInvestigationReport(value: unknown): InvestigationResult {
  if (!isRecord(value)) {
    throw new Error('The PANNs Space returned an invalid investigation report.')
  }
  const report = value
  if (
    typeof report.duration_seconds !== 'number'
    || typeof report.window_seconds !== 'number'
    || typeof report.review_count !== 'number'
    || typeof report.summary !== 'string'
    || typeof report.disclaimer !== 'string'
    || !Array.isArray(report.segments)
    || !Array.isArray(report.event_counts)
    || !Array.isArray(report.detected_sounds)
    || !Array.isArray(report.recommendations)
    || !Array.isArray(report.agent_trace)
  ) {
    throw new Error('The PANNs Space returned an invalid investigation report.')
  }
  if (!report.recommendations.every((item) => typeof item === 'string')) {
    throw new Error('The PANNs Space returned an invalid investigation report.')
  }

  return {
    duration_seconds: report.duration_seconds,
    window_seconds: report.window_seconds,
    segments: report.segments.map(parseInvestigationSegment),
    event_counts: report.event_counts.map(parseEventCount),
    detected_sounds: report.detected_sounds.map(parseDetectedSound),
    review_count: report.review_count,
    summary: report.summary,
    recommendations: report.recommendations,
    agent_trace: report.agent_trace.map(parseAgentTrace),
    disclaimer: report.disclaimer,
  }
}

function parseInvestigationBatch(value: unknown): InvestigationBatchResult {
  if (
    !isRecord(value)
    || typeof value.file_count !== 'number'
    || !Array.isArray(value.files)
    || typeof value.disclaimer !== 'string'
  ) {
    throw new Error('The audio service returned an invalid batch report.')
  }
  const files = value.files.map((item) => {
    if (!isRecord(item) || typeof item.filename !== 'string') {
      throw new Error('The audio service returned an invalid file report.')
    }
    return {
      filename: item.filename,
      report: parseInvestigationReport(item.report),
    }
  })
  if (value.file_count !== files.length) {
    throw new Error('The audio service returned an incomplete batch report.')
  }
  return { file_count: value.file_count, files, disclaimer: value.disclaimer }
}

function validateBatchSize(
  batch: InvestigationBatchResult,
  expectedCount: number,
) {
  if (batch.file_count !== expectedCount) {
    throw new Error('The audio service returned an incomplete batch report.')
  }
  return batch
}

function apiUrl(path: string) {
  return `${API_BASE}${path}`
}

async function getGradioClient() {
  if (!HF_SPACE_ID) {
    throw new Error('The Hugging Face ZeroGPU Space is not configured.')
  }
  if (!gradioClient) {
    gradioClient = Client.connect(HF_SPACE_ID)
  }
  try {
    return await gradioClient
  } catch (error) {
    gradioClient = null
    throw error
  }
}

async function requestPrediction(file: File): Promise<Prediction> {
  if (HF_SPACE_ID) {
    const client = await getGradioClient()
    const response = await client.predict('/classify', [handle_file(file)])
    return parseGradioPrediction(response.data)
  }

  const formData = new FormData()
  formData.append('file', file)
  const response = await fetch(apiUrl('/api/predict'), {
    method: 'POST',
    body: formData,
  })
  const result = (await response.json()) as Prediction & { detail?: string }
  if (!response.ok) {
    throw new Error(result.detail ?? 'Could not analyze this audio.')
  }
  return result
}

async function requestInvestigation(
  files: File[],
): Promise<InvestigationBatchResult> {
  if (HF_SPACE_ID) {
    const client = await getGradioClient()
    const response = await client.predict(
      '/investigate_batch',
      [files.map((file) => handle_file(file))],
    )
    return validateBatchSize(
      parseInvestigationBatch(
        Array.isArray(response.data) ? response.data[0] : null,
      ),
      files.length,
    )
  }

  const formData = new FormData()
  files.forEach((file) => formData.append('files', file))
  const response = await fetch(apiUrl('/api/agent/analyze-batch'), {
    method: 'POST',
    body: formData,
  })
  const result = (await response.json().catch(() => null)) as
    | (InvestigationBatchResult & { detail?: string })
    | null
  if (!response.ok) {
    throw new Error(result?.detail ?? 'Could not investigate this recording.')
  }
  if (!result) {
    throw new Error('The audio service returned an empty investigation report.')
  }
  return validateBatchSize(parseInvestigationBatch(result), files.length)
}

function prettyLabel(label: string) {
  return label.replaceAll('_', ' ')
}

type SoundInsight = {
  description: string
  relevance: string
  relevanceNote: string
}

const SOUND_INSIGHTS: Record<string, SoundInsight> = {
  dog: {
    description: 'Animal activity captured in the surrounding environment.',
    relevance: 'Low',
    relevanceNote: 'Environmental context; verify the sound before drawing conclusions.',
  },
  rain: {
    description: 'Ambient weather sound commonly present in outdoor recordings.',
    relevance: 'Low',
    relevanceNote: 'Useful environmental context rather than a verified incident.',
  },
  helicopter: {
    description: 'A possible airborne mechanical sound.',
    relevance: 'Medium',
    relevanceNote: 'May provide transport or public-safety context.',
  },
  siren: {
    description: 'A possible emergency-vehicle or warning siren sound.',
    relevance: 'High',
    relevanceNote: 'Review the recording; this label alone does not verify an emergency.',
  },
  footsteps: {
    description: 'A possible repeated footstep or walking sound.',
    relevance: 'Medium',
    relevanceNote: 'May provide motion or presence context; it cannot identify a person.',
  },
  hand_saw: {
    description: 'A possible sawing or tool-use sound.',
    relevance: 'Medium',
    relevanceNote: 'Environmental activity cue; the model cannot determine intent.',
  },
  clock_alarm: {
    description: 'A possible alarm or clock signal.',
    relevance: 'Medium',
    relevanceNote: 'Review the audio to distinguish an alarm from similar tones.',
  },
  glass_breaking: {
    description: 'A possible glass impact or breakage sound.',
    relevance: 'High',
    relevanceNote: 'Potentially notable audio; confirm by listening to the recording.',
  },
  train: {
    description: 'A possible train or rail-transport sound.',
    relevance: 'Low',
    relevanceNote: 'Mostly useful as transport and location context.',
  },
  crackling_fire: {
    description: 'A possible fire or crackling-material sound.',
    relevance: 'Medium',
    relevanceNote: 'Review the recording; this label is not a fire alarm.',
  },
  crying_baby: {
    description: 'A possible infant cry or distressed vocal sound.',
    relevance: 'Medium',
    relevanceNote: 'Audio category only; the system does not assess wellbeing.',
  },
  cat: {
    description: 'A possible cat vocalization or animal sound.',
    relevance: 'Low',
    relevanceNote: 'Environmental context; verify against the recording.',
  },
  car_horn: {
    description: 'A possible vehicle horn or road sound.',
    relevance: 'Medium',
    relevanceNote: 'May provide traffic or outdoor context.',
  },
  thunderstorm: {
    description: 'A possible thunder or storm sound.',
    relevance: 'Low',
    relevanceNote: 'Natural-weather context; not a verified hazard alert.',
  },
  church_bells: {
    description: 'A possible bell sound in a public or outdoor environment.',
    relevance: 'Low',
    relevanceNote: 'Routine ambient context in many settings.',
  },
  human_voice: {
    description: 'A possible human speech or vocalization sound.',
    relevance: 'Medium',
    relevanceNote: 'Sound category only; no speech transcription or speaker identification is performed.',
  },
}

function soundInsight(label: string): SoundInsight {
  const normalized = label.toLowerCase().replaceAll('_', ' ')
  if (/speech|speaking|conversation|narration|shout|scream|yell|laugh|whisper|breathing/.test(normalized)) {
    return SOUND_INSIGHTS.human_voice
  }
  if (/bark|dog/.test(normalized)) return SOUND_INSIGHTS.dog
  if (/meow|cat/.test(normalized)) return SOUND_INSIGHTS.cat
  if (/rain|raindrop/.test(normalized)) return SOUND_INSIGHTS.rain
  if (/thunder/.test(normalized)) return SOUND_INSIGHTS.thunderstorm
  if (/siren/.test(normalized)) return SOUND_INSIGHTS.siren
  if (/footstep/.test(normalized)) return SOUND_INSIGHTS.footsteps
  if (/glass.*break|breaking.*glass/.test(normalized)) return SOUND_INSIGHTS.glass_breaking
  if (/horn/.test(normalized)) return SOUND_INSIGHTS.car_horn
  if (/fire|crackle/.test(normalized)) return SOUND_INSIGHTS.crackling_fire
  if (/helicopter/.test(normalized)) return SOUND_INSIGHTS.helicopter
  if (/train/.test(normalized)) return SOUND_INSIGHTS.train
  if (/alarm|clock/.test(normalized)) return SOUND_INSIGHTS.clock_alarm
  if (/sawing|hand saw/.test(normalized)) return SOUND_INSIGHTS.hand_saw
  return {
    description: 'A model-predicted sound category from the recording.',
    relevance: 'Context',
    relevanceNote: 'Use as an audio-review cue, not as a verified event or alert.',
  }
}

function formatTime(seconds: number) {
  const minutes = Math.floor(seconds / 60)
  const remainingSeconds = seconds - minutes * 60
  return `${String(minutes).padStart(2, '0')}:${remainingSeconds
    .toFixed(1)
    .padStart(4, '0')}`
}

function csvCell(value: string | number) {
  let text = String(value)
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`
  return `"${text.replaceAll('"', '""')}"`
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function downloadCsvReport(batch: InvestigationBatchResult) {
  const rows: (string | number)[][] = [
    [
      'recording',
      'sound',
      'model',
      'start_seconds',
      'end_seconds',
      'average_score_percent',
      'max_score_percent',
      'windows',
      'top_1_output',
      'top_1_score_percent',
      'top_2_output',
      'top_2_score_percent',
      'top_3_output',
      'top_3_score_percent',
      'top_4_output',
      'top_4_score_percent',
      'top_5_output',
      'top_5_score_percent',
    ],
  ]
  for (const { filename, report } of batch.files) {
    for (const event of report.detected_sounds) {
      const topOutputs = eventModelOutputs(report, event)
      rows.push([
        filename,
        event.label,
        event.source,
        event.start_seconds,
        event.end_seconds,
        event.average_confidence,
        event.max_confidence,
        event.window_count,
        ...Array.from({ length: 5 }, (_, index) => [
          topOutputs[index]?.[0] ?? '',
          topOutputs[index]?.[1] ?? '',
        ]).flat(),
      ])
    }
  }
  const csv = `\uFEFF${rows.map((row) => row.map(csvCell).join(',')).join('\r\n')}`
  downloadBlob(new Blob([csv], { type: 'text/csv;charset=utf-8' }), 'neurosound-investigation.csv')
}

async function downloadPdfReport(batch: InvestigationBatchResult) {
  const { jsPDF } = await import('jspdf')
  const pdf = new jsPDF()
  const pageHeight = pdf.internal.pageSize.getHeight()
  let y = 18

  function ensureSpace(height: number) {
    if (y + height > pageHeight - 16) {
      pdf.addPage()
      y = 18
    }
  }

  pdf.setFontSize(19)
  pdf.setTextColor(28, 55, 42)
  pdf.text('NeuroSound Investigation Report', 14, y)
  y += 8
  pdf.setFontSize(9)
  pdf.setTextColor(100, 112, 104)
  pdf.text(`Generated ${new Date().toLocaleString()} · ${batch.file_count} recording(s)`, 14, y)
  y += 11

  for (const { filename, report } of batch.files) {
    ensureSpace(32)
    pdf.setDrawColor(66, 116, 87)
    pdf.setFillColor(239, 247, 241)
    pdf.roundedRect(14, y - 5, 182, 22, 2, 2, 'FD')
    pdf.setFontSize(12)
    pdf.setTextColor(28, 55, 42)
    pdf.text(filename, 18, y + 2, { maxWidth: 174 })
    pdf.setFontSize(8)
    pdf.setTextColor(76, 91, 82)
    pdf.text(
      `${report.duration_seconds.toFixed(1)} sec · ${report.segments.length} windows · ${report.review_count} review flag(s)`,
      18,
      y + 10,
    )
    y += 23

    pdf.setFontSize(9)
    pdf.setTextColor(52, 65, 57)
    const summaryLines = pdf.splitTextToSize(report.summary, 180) as string[]
    ensureSpace(summaryLines.length * 5 + 6)
    pdf.text(summaryLines, 14, y)
    y += summaryLines.length * 5 + 5

    pdf.setFontSize(10)
    pdf.setTextColor(28, 55, 42)
    pdf.text('Detected sound candidates', 14, y)
    y += 6
    if (!report.detected_sounds.length) {
      pdf.setFontSize(9)
      pdf.text('No sound candidates were returned.', 14, y)
      y += 7
    }

    for (const event of report.detected_sounds) {
      const modelOutputs = eventModelOutputs(report, event)
      const outputLines = modelOutputs.flatMap(([label, score], index) =>
        pdf.splitTextToSize(
          `#${index + 1} ${prettyLabel(label)}: ${score.toFixed(2)}%`,
          174,
        ) as string[],
      )
      const cardHeight = 15 + outputLines.length * 3.5
      ensureSpace(cardHeight + 3)
      pdf.setDrawColor(218, 228, 220)
      pdf.setFillColor(250, 252, 250)
      pdf.roundedRect(14, y - 4, 182, cardHeight, 1.5, 1.5, 'FD')
      pdf.setFontSize(9)
      pdf.setTextColor(35, 54, 42)
      pdf.text(prettyLabel(event.label), 18, y + 1, { maxWidth: 93 })
      pdf.setFontSize(7)
      pdf.setTextColor(92, 105, 96)
      pdf.text(
        `${event.source} · ${formatTime(event.start_seconds)}–${formatTime(event.end_seconds)} · ${event.average_confidence.toFixed(1)}% avg / ${event.max_confidence.toFixed(1)}% max`,
        18,
        y + 7,
        { maxWidth: 174 },
      )
      if (outputLines.length) {
        pdf.setFontSize(6.5)
        pdf.text(outputLines, 18, y + 12, { maxWidth: 174, lineHeightFactor: 1.15 })
      }
      y += cardHeight + 2
    }

    ensureSpace(18)
    pdf.setFontSize(7)
    pdf.setTextColor(106, 112, 108)
    const disclaimerLines = pdf.splitTextToSize(report.disclaimer, 180) as string[]
    pdf.text(disclaimerLines, 14, y)
    y += disclaimerLines.length * 4 + 8
  }

  downloadBlob(pdf.output('blob'), 'neurosound-investigation.pdf')
}

function eventModelOutputs(report: InvestigationResult, event: DetectedSound) {
  const scores = new Map<string, number>()
  for (const segment of report.segments) {
    if (
      segment.start_seconds >= event.end_seconds
      || segment.end_seconds <= event.start_seconds
    ) continue
    const outputs = event.source === 'PANNs AudioSet'
      ? segment.audioset_predictions
      : segment.top_predictions
    for (const output of outputs) {
      scores.set(
        output.label,
        Math.max(scores.get(output.label) ?? 0, output.probability),
      )
    }
  }
  return [...scores.entries()]
    .sort((left, right) => right[1] - left[1])
    .slice(0, 5)
}

function soundScoreStatus(score: number) {
  if (score >= 80) return { label: 'High model score', status: 'high' }
  if (score >= 55) return { label: 'Moderate model score', status: 'medium' }
  return { label: 'Low model score', status: 'low' }
}

function encodeMonoWav(audioBuffer: AudioBuffer): Blob {
  const sourceRate = audioBuffer.sampleRate
  const outputLength = Math.min(
    RECORDING_SAMPLE_RATE * MAX_RECORDING_SECONDS,
    Math.floor(audioBuffer.length * RECORDING_SAMPLE_RATE / sourceRate),
  )
  if (!outputLength) throw new Error('The microphone recording contains no audio.')

  const mono = new Float32Array(audioBuffer.length)
  for (let channelIndex = 0; channelIndex < audioBuffer.numberOfChannels; channelIndex += 1) {
    const channel = audioBuffer.getChannelData(channelIndex)
    for (let frame = 0; frame < channel.length; frame += 1) {
      mono[frame] += channel[frame] / audioBuffer.numberOfChannels
    }
  }

  const pcm = new ArrayBuffer(44 + outputLength * 2)
  const view = new DataView(pcm)
  const writeText = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index))
    }
  }
  writeText(0, 'RIFF')
  view.setUint32(4, 36 + outputLength * 2, true)
  writeText(8, 'WAVE')
  writeText(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, RECORDING_SAMPLE_RATE, true)
  view.setUint32(28, RECORDING_SAMPLE_RATE * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeText(36, 'data')
  view.setUint32(40, outputLength * 2, true)

  for (let frame = 0; frame < outputLength; frame += 1) {
    const sourcePosition = frame * sourceRate / RECORDING_SAMPLE_RATE
    const leftIndex = Math.floor(sourcePosition)
    const rightIndex = Math.min(leftIndex + 1, mono.length - 1)
    const fraction = sourcePosition - leftIndex
    const sample = mono[leftIndex] * (1 - fraction) + mono[rightIndex] * fraction
    const clamped = Math.max(-1, Math.min(1, sample))
    view.setInt16(
      44 + frame * 2,
      clamped < 0 ? clamped * 32_768 : clamped * 32_767,
      true,
    )
  }

  return new Blob([pcm], { type: 'audio/wav' })
}

async function convertRecordingToWav(recording: Blob): Promise<Blob> {
  const audioContext = new AudioContext()
  try {
    const decoded = await audioContext.decodeAudioData(await recording.arrayBuffer())
    return encodeMonoWav(decoded)
  } finally {
    await audioContext.close()
  }
}

function formatDuration(seconds: number) {
  return `00:${String(seconds).padStart(2, '0')}`
}

function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [demos, setDemos] = useState<DemoSample[]>([])
  const [mode, setMode] = useState<'upload' | 'demo'>('upload')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [selectedDemo, setSelectedDemo] = useState<DemoSample | null>(null)
  const [fileUrl, setFileUrl] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [serviceError, setServiceError] = useState('')
  const [investigationFiles, setInvestigationFiles] = useState<File[]>([])
  const [investigationResult, setInvestigationResult] =
    useState<InvestigationBatchResult | null>(null)
  const [investigationLoading, setInvestigationLoading] = useState(false)
  const [investigationError, setInvestigationError] = useState('')
  const [microphonePreparing, setMicrophonePreparing] = useState(false)
  const [microphoneRecording, setMicrophoneRecording] = useState(false)
  const [microphoneSeconds, setMicrophoneSeconds] = useState(0)
  const [microphoneMessage, setMicrophoneMessage] = useState('')
  const [microphoneError, setMicrophoneError] = useState('')
  const microphoneRecorderRef = useRef<MediaRecorder | null>(null)
  const microphoneStreamRef = useRef<MediaStream | null>(null)
  const microphoneChunksRef = useRef<Blob[]>([])
  const microphoneStartRef = useRef(0)
  const microphoneTimerRef = useRef<number | null>(null)
  const audioPreviewUrlsRef = useRef(new Map<File, string>())
  const [audioPreviewUrls, setAudioPreviewUrls] =
    useState<Map<File, string>>(() => new Map())

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      try {
        const [healthResponse, metricsResponse, demosResponse] =
          await Promise.all([
            fetch(apiUrl('/api/health')),
            fetch(apiUrl('/api/metrics')),
            fetch(apiUrl('/api/demos')),
          ])

        if (!healthResponse.ok || !metricsResponse.ok || !demosResponse.ok) {
          throw new Error('The audio service returned an error.')
        }

        const [healthData, metricsData, demoData] = await Promise.all([
          healthResponse.json() as Promise<Health>,
          metricsResponse.json() as Promise<Metrics>,
          demosResponse.json() as Promise<DemoSample[]>,
        ])

        if (!cancelled) {
          setHealth(healthData)
          setMetrics(metricsData)
          setDemos(demoData)
          setServiceError('')
        }
      } catch {
        if (!cancelled) {
          setServiceError(
            HF_SPACE_ID
              ? 'The metadata and demo API is temporarily unavailable; uploaded audio can still be analyzed by the configured PANNs Space.'
              : 'The API is not reachable. Start the FastAPI backend and refresh this page.',
          )
        }
      }
    }

    void loadDashboard()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!fileUrl) return
    return () => {
      URL.revokeObjectURL(fileUrl)
    }
  }, [fileUrl])

  useEffect(() => () => {
    if (microphoneTimerRef.current !== null) {
      window.clearInterval(microphoneTimerRef.current)
    }
    const recorder = microphoneRecorderRef.current
    if (recorder) {
      recorder.onstop = null
      recorder.ondataavailable = null
      if (recorder.state !== 'inactive') recorder.stop()
    }
    microphoneStreamRef.current?.getTracks().forEach((track) => track.stop())
    for (const url of audioPreviewUrlsRef.current.values()) {
      URL.revokeObjectURL(url)
    }
    audioPreviewUrlsRef.current.clear()
  }, [])

  const audioUrl = useMemo(() => {
    if (selectedFile) return fileUrl
    if (selectedDemo) return apiUrl(selectedDemo.audio_url)
    return null
  }, [fileUrl, selectedDemo, selectedFile])

  const modelReady = HF_SPACE_ID
    ? true
    : Boolean(health?.status === 'online' && health.model_bundle_available)

  function resetResult() {
    setPrediction(null)
    setError('')
  }

  function chooseFile(file: File | undefined) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.wav')) {
      setError('Please choose a WAV audio file.')
      return
    }
    if (file.size > MAX_FILE_SIZE) {
      setError('The file is larger than 25 MB. Choose a smaller WAV file.')
      return
    }

    setError('')
    setSelectedDemo(null)
    setSelectedFile(file)
    setFileUrl(URL.createObjectURL(file))
    resetResult()
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.currentTarget.files?.[0])
    event.currentTarget.value = ''
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setDragging(false)
    chooseFile(event.dataTransfer.files[0])
  }

  function chooseDemo(sample: DemoSample) {
    setMode('demo')
    setSelectedFile(null)
    setFileUrl(null)
    setSelectedDemo(sample)
    resetResult()
  }

  async function analyzeAudio() {
    if (!modelReady || (!selectedFile && !selectedDemo)) return

    setLoading(true)
    setError('')

    try {
      let file = selectedFile
      if (!file && selectedDemo) {
        const sampleResponse = await fetch(apiUrl(selectedDemo.audio_url))
        if (!sampleResponse.ok) {
          throw new Error('Could not load the selected demo audio.')
        }
        const sampleBlob = await sampleResponse.blob()
        file = new File([sampleBlob], selectedDemo.filename, {
          type: 'audio/wav',
        })
      }
      if (!file) return

      const result = await requestPrediction(file)

      setPrediction(result)
      setHistory((previous) =>
        [
          {
            id: Date.now(),
            filename: file.name,
            label: result.label,
            confidence: result.confidence,
          },
          ...previous,
        ].slice(0, 4),
      )
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : 'Something went wrong while analyzing the audio.',
      )
    } finally {
      setLoading(false)
    }
  }

  function addInvestigationFiles(files: File[]) {
    if (!files.length) return
    const existingKeys = new Set(
      investigationFiles.map((file) => `${file.name}:${file.size}:${file.lastModified}`),
    )
    const newFiles = files.filter(
      (file) => !existingKeys.has(`${file.name}:${file.size}:${file.lastModified}`),
    )
    if (!newFiles.length) {
      setInvestigationError('Those recording(s) are already in the selection.')
      return
    }

    if (investigationFiles.length + newFiles.length > MAX_INVESTIGATION_FILES) {
      setInvestigationError('Choose no more than three WAV files per investigation.')
      return
    }
    const invalidFile = newFiles.find((file) => !file.name.toLowerCase().endsWith('.wav'))
    if (invalidFile) {
      setInvestigationError(`${invalidFile.name} is not a WAV audio file.`)
      return
    }
    const oversizedFile = newFiles.find((file) => file.size > MAX_FILE_SIZE)
    if (oversizedFile) {
      setInvestigationError(`${oversizedFile.name} exceeds the 25 MB per-file limit.`)
      return
    }

    const nextFiles = [...investigationFiles, ...newFiles]
    const nextUrls = new Map(audioPreviewUrlsRef.current)
    for (const file of newFiles) {
      nextUrls.set(file, URL.createObjectURL(file))
    }
    audioPreviewUrlsRef.current = nextUrls
    setAudioPreviewUrls(nextUrls)
    setInvestigationFiles(nextFiles)
    setInvestigationResult(null)
    setInvestigationError('')
    setMicrophoneError('')
    setMicrophoneMessage('')
  }

  function removeInvestigationFile(index: number) {
    const file = investigationFiles[index]
    if (file) {
      const url = audioPreviewUrlsRef.current.get(file)
      if (url) URL.revokeObjectURL(url)
      const nextUrls = new Map(audioPreviewUrlsRef.current)
      nextUrls.delete(file)
      audioPreviewUrlsRef.current = nextUrls
      setAudioPreviewUrls(nextUrls)
    }
    setInvestigationFiles(investigationFiles.filter((_, fileIndex) => fileIndex !== index))
    setInvestigationResult(null)
    setInvestigationError('')
    setMicrophoneMessage('')
  }

  function getInvestigationAudioUrl(index: number) {
    const file = investigationFiles[index]
    return file ? audioPreviewUrls.get(file) : undefined
  }

  function stopMicrophoneRecording() {
    const recorder = microphoneRecorderRef.current
    if (recorder && recorder.state !== 'inactive') {
      recorder.stop()
    }
  }

  async function startMicrophoneRecording() {
    if (investigationFiles.length >= MAX_INVESTIGATION_FILES) {
      setMicrophoneError('Remove a recording before adding a microphone clip.')
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setMicrophoneError('This browser does not support microphone recording.')
      return
    }
    if (!window.isSecureContext) {
      setMicrophoneError('Microphone access requires HTTPS or localhost.')
      return
    }

    setMicrophoneError('')
    setMicrophoneMessage('')
    setMicrophonePreparing(true)
    let stream: MediaStream | null = null

    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const supportedTypes = [
        'audio/webm;codecs=opus',
        'audio/mp4',
        'audio/ogg;codecs=opus',
        'audio/webm',
      ]
      const mimeType = supportedTypes.find((type) => MediaRecorder.isTypeSupported(type))
      const recorder = new MediaRecorder(
        stream,
        mimeType ? { mimeType } : undefined,
      )
      microphoneStreamRef.current = stream
      microphoneRecorderRef.current = recorder
      microphoneChunksRef.current = []
      microphoneStartRef.current = Date.now()
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) microphoneChunksRef.current.push(event.data)
      }
      recorder.onstop = async () => {
        const elapsedSeconds = Math.min(
          MAX_RECORDING_SECONDS,
          Math.max(1, Math.ceil((Date.now() - microphoneStartRef.current) / 1000)),
        )
        if (microphoneTimerRef.current !== null) {
          window.clearInterval(microphoneTimerRef.current)
          microphoneTimerRef.current = null
        }
        microphoneStreamRef.current?.getTracks().forEach((track) => track.stop())
        microphoneStreamRef.current = null
        microphoneRecorderRef.current = null
        setMicrophoneRecording(false)
        setMicrophonePreparing(true)

        try {
          const recordedBlob = new Blob(microphoneChunksRef.current, {
            type: recorder.mimeType || 'audio/webm',
          })
          microphoneChunksRef.current = []
          if (!recordedBlob.size) {
            throw new Error('The microphone produced an empty recording.')
          }
          const wavBlob = await convertRecordingToWav(recordedBlob)
          const filename = `microphone-${new Date().toISOString().replaceAll(':', '-')}.wav`
          const wavFile = new File([wavBlob], filename, { type: 'audio/wav' })
          addInvestigationFiles([wavFile])
          setMicrophoneSeconds(elapsedSeconds)
          setMicrophoneMessage(
            `Recorded ${elapsedSeconds} second(s) as WAV. Run the investigation to analyze it.`,
          )
        } catch (caught) {
          setMicrophoneError(
            caught instanceof Error
              ? `Could not prepare the microphone WAV: ${caught.message}`
              : 'Could not prepare the microphone WAV.',
          )
        } finally {
          setMicrophonePreparing(false)
        }
      }
      recorder.start(250)
      setMicrophoneRecording(true)
      setMicrophoneSeconds(0)
      microphoneTimerRef.current = window.setInterval(() => {
        const elapsedMs = Date.now() - microphoneStartRef.current
        setMicrophoneSeconds(
          Math.min(MAX_RECORDING_SECONDS, Math.floor(elapsedMs / 1000)),
        )
        if (elapsedMs >= MAX_RECORDING_SECONDS * 1000) {
          stopMicrophoneRecording()
        }
      }, 250)
    } catch (caught) {
      stream?.getTracks().forEach((track) => track.stop())
      microphoneStreamRef.current = null
      microphoneRecorderRef.current = null
      const errorName = caught instanceof DOMException ? caught.name : ''
      const message = errorName === 'NotAllowedError'
        ? 'Microphone permission was denied. Allow microphone access in your browser and try again.'
        : errorName === 'NotFoundError'
          ? 'No microphone was found on this device.'
          : caught instanceof Error
            ? caught.message
            : 'Could not start microphone recording.'
      setMicrophoneError(message)
    } finally {
      setMicrophonePreparing(false)
    }
  }

  async function runInvestigation() {
    if (!modelReady || !investigationFiles.length) return

    setInvestigationLoading(true)
    setInvestigationError('')
    setInvestigationResult(null)

    try {
      const result = await requestInvestigation(investigationFiles)
      setInvestigationResult(result)
    } catch (caught) {
      setInvestigationError(
        caught instanceof Error
          ? caught.message
          : 'Something went wrong while investigating the recording.',
      )
    } finally {
      setInvestigationLoading(false)
    }
  }

  const activeName = selectedFile?.name ?? selectedDemo?.title ?? ''

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="NeuroSound home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 36 36">
              <path d="M5 19h4l3-9 5 17 4-13 3 8h7" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>Neuro<span>Sound</span></strong>
            <small>ACOUSTIC MONITORING &amp; SURVEILLANCE</small>
          </span>
        </a>

        <nav className="topnav" aria-label="Main navigation">
          <a href="#analyze">Analyze audio</a>
          <a href="#investigation">Agent workflow</a>
          <a href="#performance">Model performance</a>
        </nav>

        <div
          className={`service-status ${modelReady ? 'is-online' : 'is-offline'}`}
          role="status"
        >
          <span className="status-dot" />
          {modelReady
            ? HF_SPACE_ID ? 'PANNs ZeroGPU configured' : 'PANNs service online'
            : 'Connecting to model'}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="eyebrow-line" />
              SOUND AWARENESS, REIMAGINED
            </div>
            <h1>
              Hear the world
              <br />
              <em>more clearly.</em>
            </h1>
            <p>
              Explore environmental sounds with an AudioSet-pretrained PANNs
              model and an interactive, five-model classifier.
            </p>
            <a className="text-link" href="#analyze">
              Start analyzing <span aria-hidden="true">↓</span>
            </a>
          </div>
          <div className="hero-visual" aria-hidden="true">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="sound-core">
              <span />
              <span />
              <span />
              <span />
              <span />
            </div>
            <div className="visual-caption">
              <span>LIVE SOUND</span>
              <strong>50 environmental classes</strong>
            </div>
          </div>
        </section>

        <section className="metrics-strip" id="performance">
          <div className="metric-card primary-metric">
            <span className="metric-label">5-FOLD CV ACCURACY</span>
            <strong>{metrics ? `${metrics.mean_accuracy.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Official ESC-50 evaluation</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">MEAN MACRO F1</span>
            <strong>{metrics ? `${metrics.mean_f1_macro.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Balanced across 50 classes</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">TEST CLIPS</span>
            <strong>{metrics?.unique_test_samples.toLocaleString() ?? '—'}</strong>
            <span className="metric-footnote">
              Each clip tested once
            </span>
          </div>
          <div className="metric-note">
            <span className="note-icon" aria-hidden="true">i</span>
            <p>
              These are mean scores from five held-out folds. The live
              probability-averaged ensemble has not been evaluated separately.
            </p>
          </div>
        </section>

        {serviceError && (
          <div className="service-error" role="alert">
            <strong>Audio service unavailable</strong>
            <span>{serviceError}</span>
          </div>
        )}

        {health && !HF_SPACE_ID && !health.model_bundle_available && (
          <div className="service-error" role="alert">
            <strong>PANNs model bundle not found</strong>
            <span>Check that the backend can access the models folder.</span>
          </div>
        )}

        <section className="workspace-grid" id="analyze">
          <div className="panel analyzer-panel">
            <div className="panel-heading">
              <div>
                <span className="section-index">01 / AUDIO INPUT</span>
                <h2>Give the model a sound</h2>
                <p>Upload a WAV clip or start with one of the prepared samples.</p>
              </div>
              <span className="duration-chip">5 SEC ANALYSIS WINDOW</span>
            </div>

            <div className="mode-tabs" role="tablist" aria-label="Audio source">
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'upload'}
                className={mode === 'upload' ? 'active' : ''}
                onClick={() => {
                  setMode('upload')
                  setSelectedDemo(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Upload a clip
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'demo'}
                className={mode === 'demo' ? 'active' : ''}
                onClick={() => {
                  setMode('demo')
                  setSelectedFile(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Try a demo
              </button>
            </div>

            {mode === 'upload' ? (
              <label
                className={`drop-zone ${dragging ? 'is-dragging' : ''}`}
                onDragOver={(event) => {
                  event.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  type="file"
                  accept=".wav,audio/wav"
                  onChange={handleFileChange}
                />
                <span className="upload-glyph" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v4h16v-4" />
                  </svg>
                </span>
                <strong>
                  {selectedFile ? selectedFile.name : 'Drop your WAV file here'}
                </strong>
                <span>
                  {selectedFile
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze`
                    : 'or click to browse · WAV only · up to 25 MB'}
                </span>
                <span className="browse-button">
                  {selectedFile ? 'Choose another file' : 'Browse files'}
                </span>
              </label>
            ) : (
              <div className="demo-area">
                <div className="demo-toolbar">
                  <span>CHOOSE A PREPARED ESC-50 CLIP</span>
                  <span>{demos.length} samples</span>
                </div>
                <div className="demo-grid">
                  {demos.map((sample) => (
                    <button
                      type="button"
                      className={`demo-card ${selectedDemo?.filename === sample.filename ? 'selected' : ''}`}
                      key={sample.filename}
                      onClick={() => chooseDemo(sample)}
                    >
                      {sample.image_url ? (
                        <img
                          src={apiUrl(sample.image_url)}
                          alt={`${prettyLabel(sample.category)} example`}
                        />
                      ) : (
                        <span className="demo-image-placeholder" aria-hidden="true">♪</span>
                      )}
                      <span className="demo-card-copy">
                        <strong>{prettyLabel(sample.category)}</strong>
                        <small>{sample.title}</small>
                      </span>
                      <span className="demo-play" aria-hidden="true">▶</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {audioUrl && (
              <div className="audio-preview">
                <div className="preview-label">
                  <span className="playing-bars" aria-hidden="true"><i /><i /><i /></span>
                  <span>PREVIEWING <strong>{activeName}</strong></span>
                </div>
                <audio controls src={audioUrl} aria-label="Selected audio preview" />
              </div>
            )}

            {error && <div className="error-message" role="alert">{error}</div>}

            <div className="analyze-row">
              <span className="privacy-note">
                {HF_SPACE_ID
                  ? 'Audio is sent to the configured PANNs Space; only the first 5 seconds are analyzed.'
                  : 'Audio is analyzed by the project API; only the first 5 seconds are used.'}
              </span>
              <button
                type="button"
                className="analyze-button"
                onClick={() => void analyzeAudio()}
                disabled={!modelReady || (!selectedFile && !selectedDemo) || loading}
              >
                {loading ? (
                  <>
                    <span className="spinner" />
                    Analyzing…
                  </>
                ) : (
                  <>
                    Analyze sound <span aria-hidden="true">↗</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <aside className="panel result-panel" aria-live="polite">
            <div className="panel-heading result-heading">
              <div>
                <span className="section-index">02 / MODEL OUTPUT</span>
                <h2>Sound intelligence</h2>
                <p>Your prediction and the closest alternatives.</p>
              </div>
              <span className="result-symbol" aria-hidden="true">⌁</span>
            </div>

            {prediction ? (
              <div className="prediction-result">
                {prediction.image_url && (
                  <img
                    className="result-image"
                    src={apiUrl(prediction.image_url)}
                    alt={`${prettyLabel(prediction.label)} sound category`}
                  />
                )}
                <span className="result-kicker">DETECTED SOUND</span>
                <h3>{prettyLabel(prediction.label)}</h3>
                <div className="confidence-line">
                  <span>Top model score</span>
                  <strong>{prediction.confidence.toFixed(1)}%</strong>
                </div>
                <div className="probability-list">
                  {prediction.top_predictions.map((item, index) => (
                    <div className="probability-item" key={item.label}>
                      <div className="probability-copy">
                        <span><b>{String(index + 1).padStart(2, '0')}</b> {prettyLabel(item.label)}</span>
                        <strong>{item.probability.toFixed(1)}%</strong>
                      </div>
                      <div className="probability-track">
                        <span style={{ width: `${Math.min(item.probability, 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
                <p className="result-disclaimer">
                  Scores are model probabilities, not calibrated safety alerts.
                </p>
              </div>
            ) : (
              <div className="empty-result">
                <div className="empty-wave" aria-hidden="true">
                  <span /><span /><span /><span /><span /><span /><span />
                </div>
                <strong>Waiting for a sound</strong>
                <p>Choose an audio clip, then run the analysis to see the model output here.</p>
              </div>
            )}
          </aside>
        </section>

        <section className="panel investigation-panel" id="investigation">
          <div className="panel-heading investigation-heading">
            <div>
              <span className="section-index">03 / INVESTIGATION AGENT</span>
              <h2>Investigate recordings and microphone audio</h2>
              <p>
                Review every sound candidate in the same three-part result
                layout, with timestamps and model alternatives.
              </p>
            </div>
            <span className="duration-chip">3 INPUTS · 30 SEC MAX EACH</span>
          </div>

          <div className="investigation-controls">
            <div className="investigation-file">
              <span>WAV FILES · 25 MB EACH · MICROPHONE UP TO 30 SEC</span>
              <input
                type="file"
                accept=".wav,audio/wav"
                multiple
                aria-label="Select WAV recordings"
                disabled={investigationLoading || microphonePreparing || microphoneRecording}
                onChange={(event) => {
                  addInvestigationFiles(Array.from(event.currentTarget.files ?? []))
                  event.currentTarget.value = ''
                }}
              />
              <strong>
                {investigationFiles.length
                  ? `${investigationFiles.length} recording(s) selected`
                  : 'Choose WAV files or record a microphone clip'}
              </strong>
              <small>
                {investigationFiles.length
                  ? 'Choose multiple together, or reopen the picker to add files · up to 3 total'
                  : 'Select several files together or add one at a time · each up to 30 seconds'}
              </small>
              {investigationFiles.length > 0 && (
                <ul className="selected-recordings">
                  {investigationFiles.map((file, index) => (
                    <li key={`${file.name}-${index}`}>
                      <span>{file.name}</span>
                      <small>{(file.size / (1024 * 1024)).toFixed(2)} MB</small>
                      <button
                        type="button"
                        aria-label={`Remove ${file.name}`}
                        disabled={investigationLoading || microphonePreparing || microphoneRecording}
                        onClick={() => removeInvestigationFile(index)}
                      >
                        Remove
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <div className="microphone-controls">
                <button
                  type="button"
                  className={microphoneRecording ? 'microphone-button is-recording' : 'microphone-button'}
                  onClick={() => {
                    if (microphoneRecording) stopMicrophoneRecording()
                    else void startMicrophoneRecording()
                  }}
                  disabled={
                    microphonePreparing
                    || (!microphoneRecording && investigationFiles.length >= MAX_INVESTIGATION_FILES)
                    || investigationLoading
                  }
                >
                  {microphonePreparing
                    ? 'Preparing microphone…'
                    : microphoneRecording
                      ? `Stop and save WAV · ${formatDuration(microphoneSeconds)} / 00:30`
                      : 'Record from microphone'}
                </button>
                <small>
                  Allow microphone permission. Recording stops at 30 seconds and
                  is added to the same analysis list.
                </small>
              </div>
              {microphoneMessage && (
                <p className="microphone-status" role="status">{microphoneMessage}</p>
              )}
              {microphoneError && (
                <div className="error-message" role="alert">{microphoneError}</div>
              )}
            </div>
            <button
              type="button"
              className="analyze-button investigation-button"
              onClick={() => void runInvestigation()}
              disabled={
                !modelReady
                || !investigationFiles.length
                || investigationLoading
                || microphonePreparing
                || microphoneRecording
              }
            >
              {investigationLoading ? (
                <>
                  <span className="spinner" />
                  Investigating…
                </>
              ) : (
                <>Run investigation <span aria-hidden="true">↗</span></>
              )}
            </button>
          </div>

          <p className="investigation-note">
            Each WAV is analyzed in five-second windows, one at a time. PANNs
            can score speech and footsteps, but does not transcribe speech or
            identify speakers. Predictions are not source-separated audio.
          </p>

          {investigationError && (
            <div className="error-message" role="alert">{investigationError}</div>
          )}

          {investigationResult && (
            <div className="investigation-report" aria-live="polite">
              <div className="investigation-summary">
                <div>
                  <span className="result-kicker">AGENT SUMMARY</span>
                  <p>
                    Processed {investigationResult.file_count} recording(s).
                    {' '}{investigationResult.disclaimer}
                  </p>
                </div>
                <div className="investigation-stat">
                  <strong>
                    {investigationResult.files.reduce(
                      (total, item) => total + item.report.segments.length,
                      0,
                    )}
                  </strong>
                  <span>WINDOWS</span>
                </div>
                <div className="investigation-stat">
                  <strong>
                    {investigationResult.files.reduce(
                      (total, item) => total + item.report.detected_sounds.length,
                      0,
                    )}
                  </strong>
                  <span>SOUND EVENTS</span>
                </div>
                <div className="investigation-stat">
                  <strong>
                    {investigationResult.files.reduce(
                      (total, item) => total + item.report.review_count,
                      0,
                    )}
                  </strong>
                  <span>NEED REVIEW</span>
                </div>
              </div>

              <div className="report-downloads">
                <strong>Download investigation report</strong>
                <div>
                  <button
                    type="button"
                    onClick={() => {
                      void downloadPdfReport(investigationResult).catch((caught: unknown) => {
                        setInvestigationError(
                          caught instanceof Error
                            ? `Could not create the PDF report: ${caught.message}`
                            : 'Could not create the PDF report.',
                        )
                      })
                    }}
                  >
                    Download PDF
                  </button>
                  <button type="button" onClick={() => downloadCsvReport(investigationResult)}>
                    Download CSV
                  </button>
                </div>
              </div>

              {investigationResult.files.map(({ filename, report }, fileIndex) => (
                <section className="recording-report" key={`${filename}-${fileIndex}`}>
                  <div className="recording-report-heading">
                    <div>
                      <span className="result-kicker">RECORDING {String(fileIndex + 1).padStart(2, '0')}</span>
                      <h3>{filename}</h3>
                      <p>{report.summary}</p>
                    </div>
                    <span className="duration-chip">
                      {report.duration_seconds.toFixed(1)} SEC · {report.segments.length} WINDOWS
                    </span>
                  </div>
                  {getInvestigationAudioUrl(fileIndex) && (
                    <div className="recording-audio-player">
                      <span>PLAY SOURCE RECORDING</span>
                      <audio
                        controls
                        preload="metadata"
                        src={getInvestigationAudioUrl(fileIndex)}
                        aria-label={`Play ${filename}`}
                      />
                    </div>
                  )}

                  <div className="investigation-subheading sound-events-heading">
                    <h3>Detected sound candidates</h3>
                    <span>{report.detected_sounds.length} TIMESTAMPED EVENTS</span>
                  </div>
                  {report.detected_sounds.length ? (
                    <div className="sound-event-grid">
                      {report.detected_sounds.map((event, eventIndex) => {
                        const modelOutputs = eventModelOutputs(report, event)
                        const insight = soundInsight(event.label)
                        const scoreStatus = soundScoreStatus(event.average_confidence)
                        return (
                          <article
                            className="sound-event-card"
                            key={`${event.source}-${event.label}-${event.start_seconds}-${eventIndex}`}
                          >
                            <div className="three-part-output">
                              <div className="three-part-cell">
                                <span className="three-part-heading">1. Provided Audio</span>
                                <div className="provided-audio-tile">
                                  <span className="provided-audio-glyph" aria-hidden="true">〰</span>
                                  <strong>{filename}</strong>
                                  <small>
                                    {formatTime(event.start_seconds)}–{formatTime(event.end_seconds)}
                                  </small>
                                  <small>{event.window_count} matching window(s)</small>
                                </div>
                              </div>
                              <div className="three-part-cell sound-name-panel">
                                <span className="three-part-heading">2. Sound Names</span>
                                <small>Predicted sound name</small>
                                <strong>{prettyLabel(event.label)}</strong>
                                <small>Model: {event.source}</small>
                                <small>Average score</small>
                                <b>{event.average_confidence.toFixed(2)}%</b>
                              </div>
                              <div className="three-part-cell predicted-image-panel">
                                <span className="three-part-heading">3. Predicted Image of Audio</span>
                                {event.image_url ? (
                                  <>
                                    <img
                                      src={apiUrl(event.image_url)}
                                      alt={`${prettyLabel(event.label)} category reference`}
                                      loading="lazy"
                                    />
                                    <small>Category reference image</small>
                                  </>
                                ) : (
                                  <>
                                    <span className="sound-event-placeholder" aria-hidden="true">♫</span>
                                    <small>No category reference image available</small>
                                  </>
                                )}
                              </div>
                            </div>

                            <div className="event-insight-grid">
                              <div className={`event-insight-card score-${scoreStatus.status}`}>
                                <span>Confidence Status</span>
                                <strong>{scoreStatus.label}</strong>
                                <small>{event.average_confidence.toFixed(2)}% uncalibrated model score</small>
                              </div>
                              <div className="event-insight-card">
                                <span>Surveillance Relevance</span>
                                <strong>{insight.relevance}</strong>
                                <small>{insight.relevanceNote}</small>
                              </div>
                              <div className="event-insight-card">
                                <span>Class Interpretation</span>
                                <strong>{prettyLabel(event.label)}</strong>
                                <small>{insight.description}</small>
                              </div>
                            </div>

                            <div className="event-model-outputs">
                              <div className="investigation-subheading">
                                <h4>Top 5 Model Outputs</h4>
                                <span>
                                  {event.source} · max score in event windows
                                </span>
                              </div>
                              <div className="event-softmax-grid">
                                {modelOutputs.map(([label, score], index) => (
                                  <div
                                    className={`event-softmax-card ${index === 0 ? 'top' : ''}`}
                                    key={label}
                                  >
                                    <span>#{index + 1}</span>
                                    <strong>{prettyLabel(label)}</strong>
                                    <b>{score.toFixed(2)}%</b>
                                    <div className="event-softmax-track">
                                      <span style={{ width: `${Math.min(Math.max(score, 0), 100)}%` }} />
                                    </div>
                                  </div>
                                ))}
                              </div>
                            </div>
                          </article>
                        )
                      })}
                    </div>
                  ) : (
                    <p className="empty-sounds">No sound candidates were returned for this recording.</p>
                  )}

                  <div className="investigation-subheading">
                    <h3>Recording timeline</h3>
                    <span>ESC-50 SVM + PANNs CNN14</span>
                  </div>
                  <div className="investigation-timeline">
                    {report.segments.map((segment) => (
                      <article
                        className={`timeline-segment ${segment.review_required ? 'needs-review' : ''}`}
                        key={segment.index}
                      >
                        <div className="timeline-segment-heading">
                          <span>{formatTime(segment.start_seconds)}–{formatTime(segment.end_seconds)}</span>
                          <strong>{prettyLabel(segment.label)} · ESC-50 SVM</strong>
                          <b>{segment.confidence.toFixed(1)}%</b>
                        </div>
                        <div className="timeline-score-track">
                          <span style={{ width: `${Math.min(Math.max(segment.confidence, 0), 100)}%` }} />
                        </div>
                        <div className="timeline-candidates">
                          {segment.sound_candidates
                            .filter((candidate) => candidate.source === 'PANNs AudioSet')
                            .map((candidate) => (
                              <span key={candidate.label}>
                                {prettyLabel(candidate.label)} <b>{candidate.probability.toFixed(1)}%</b>
                              </span>
                            ))}
                        </div>
                        <small>
                          {segment.review_required
                            ? 'Review suggested · competing or low SVM model scores'
                            : `Next SVM class: ${segment.top_predictions[1]
                              ? `${prettyLabel(segment.top_predictions[1].label)} (${segment.top_predictions[1].probability.toFixed(1)}%)`
                              : 'no close alternative'}`}
                        </small>
                      </article>
                    ))}
                  </div>

                  <div className="investigation-columns">
                    <aside className="agent-trace">
                      <div className="investigation-subheading">
                        <h3>Agent activity</h3>
                        <span>TOOL TRACE</span>
                      </div>
                      <ol>
                        {report.agent_trace.map((step, index) => (
                          <li key={step.tool}>
                            <span>{String(index + 1).padStart(2, '0')}</span>
                            <div>
                              <strong>{step.tool.replaceAll('_', ' ')}</strong>
                              <p>{step.detail}</p>
                            </div>
                          </li>
                        ))}
                      </ol>
                      <div className="agent-recommendations">
                        <strong>Suggested next steps</strong>
                        {report.recommendations.map((recommendation) => (
                          <p key={recommendation}>{recommendation}</p>
                        ))}
                      </div>
                    </aside>
                  </div>

                  <p className="investigation-disclaimer">{report.disclaimer}</p>
                </section>
              ))}
            </div>
          )}
        </section>

        <section className="lower-grid">
          <div className="panel folds-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">04 / EVALUATION</span>
                <h2>Across five test folds</h2>
              </div>
              <span className="fold-protocol">ESC-50 OFFICIAL SPLIT</span>
            </div>
            <div className="fold-list">
              {metrics?.fold_results.map((fold) => (
                <div className="fold-row" key={fold.fold}>
                  <span>Fold {fold.fold}</span>
                  <div className="fold-track">
                    <span style={{ width: `${fold.accuracy}%` }} />
                  </div>
                  <strong>{fold.accuracy.toFixed(1)}%</strong>
                </div>
              ))}
            </div>
            <p className="fold-caption">
              Each of the 2,000 ESC-50 clips appears in exactly one held-out test fold.
            </p>
          </div>

          <div className="panel history-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">05 / THIS SESSION</span>
                <h2>Recent analyses</h2>
              </div>
              <span className="history-count">{history.length} / 4</span>
            </div>
            {history.length ? (
              <ul className="history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <span className="history-wave" aria-hidden="true">〰</span>
                    <span className="history-copy">
                      <strong>{prettyLabel(item.label)}</strong>
                      <small>{item.filename}</small>
                    </span>
                    <b>{item.confidence.toFixed(1)}%</b>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="history-empty">
                Your latest predictions will appear here during this session.
              </div>
            )}
          </div>
        </section>
      </main>

      <footer className="footer">
        <a className="footer-brand" href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          NeuroSound <span>↗</span>
        </a>
        <span>Research prototype · ESC-50 · PANNs CNN14 + SVM</span>
        <a href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          View source code
        </a>
      </footer>
    </div>
  )
}

export default App
