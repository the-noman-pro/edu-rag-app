"use client";

import { useState, useEffect, useRef } from "react";
import {
  Download,
  Play,
  Loader2,
  CheckCircle2,
  XCircle,
  Clock,
  Plus,
  X,
} from "lucide-react";
import { triggerIngest, getJobStatus } from "@/lib/api";
import type { JobStatus } from "@/types";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";

export default function IngestPage() {
  const [datasetIds, setDatasetIds] = useState<string[]>([""]);
  const [fetchLimit, setFetchLimit] = useState<number>(5);
  const [currentJob, setCurrentJob] = useState<JobStatus | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const pollRef = useRef<NodeJS.Timeout | null>(null);

  // Cleanup polling on unmount
  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const addField = () => setDatasetIds((prev) => [...prev, ""]);
  const removeField = (idx: number) =>
    setDatasetIds((prev) => prev.filter((_, i) => i !== idx));
  const updateField = (idx: number, value: string) =>
    setDatasetIds((prev) => prev.map((v, i) => (i === idx ? value : v)));

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);

    const ids = datasetIds.map((id) => id.trim()).filter(Boolean);

    try {
      const resp = await triggerIngest({ 
        dataset_ids: ids,
        ...(ids.length === 0 ? { limit: fetchLimit } : {}) 
      });
      setCurrentJob({
        job_id: resp.job_id,
        status: resp.status,
      });

      // Start polling
      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = setInterval(async () => {
        try {
          const status = await getJobStatus(resp.job_id);
          setCurrentJob(status);
          if (status.status === "completed" || status.status === "failed") {
            if (pollRef.current) clearInterval(pollRef.current);
          }
        } catch {
          // Silently retry
        }
      }, 3000);
    } catch {
      setError("Failed to start ingestion. Check your connection.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Page header */}
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Ingest</h1>
        <p className="mt-1 text-muted-foreground">
          Trigger the pipeline to index HuggingFace datasets.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Ingest form */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Download className="h-5 w-5 text-primary" />
              New Pipeline Run
            </CardTitle>
            <CardDescription>
              Specify dataset IDs or leave empty to auto-discover popular datasets.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmit} className="space-y-4">
              <div className="space-y-3">
                <Label>Dataset IDs (optional)</Label>
                {datasetIds.map((id, idx) => (
                  <div key={idx} className="flex gap-2">
                    <Input
                      placeholder="e.g. squad, tatsu-lab/alpaca"
                      value={id}
                      onChange={(e) => updateField(idx, e.target.value)}
                    />
                    {datasetIds.length > 1 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={() => removeField(idx)}
                      >
                        <X className="h-4 w-4" />
                      </Button>
                    )}
                  </div>
                ))}
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={addField}
                >
                  <Plus className="mr-1 h-3 w-3" />
                  Add dataset
                </Button>
              </div>

              {datasetIds.filter(id => id.trim()).length === 0 && (
                <div className="space-y-3 pt-4 border-t">
                  <Label>Auto-Discovery Limit</Label>
                  <div className="flex items-center gap-4">
                    <Input
                      type="number"
                      min={1}
                      max={50}
                      value={fetchLimit}
                      onChange={(e) => setFetchLimit(Number(e.target.value))}
                      className="w-24"
                    />
                    <span className="text-sm text-muted-foreground">
                      datasets to fetch from top HuggingFace downloads
                    </span>
                  </div>
                </div>
              )}

              {error && (
                <p className="text-sm text-destructive">{error}</p>
              )}

              <Button
                type="submit"
                className="w-full"
                disabled={submitting}
              >
                {submitting ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Play className="mr-2 h-4 w-4" />
                )}
                Start Pipeline
              </Button>
            </form>
          </CardContent>
        </Card>

        {/* Job tracker */}
        <Card>
          <CardHeader>
            <CardTitle>Pipeline Status</CardTitle>
            <CardDescription>
              {currentJob
                ? `Tracking job ${currentJob.job_id.slice(0, 8)}…`
                : "No active job. Start a pipeline run."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {!currentJob ? (
              <div className="flex flex-col items-center py-12 text-muted-foreground">
                <Clock className="mb-3 h-10 w-10 opacity-30" />
                <p className="text-sm">Waiting for a pipeline run</p>
              </div>
            ) : (
              <div className="space-y-4">
                {/* Status badge */}
                <div className="flex items-center gap-3">
                  {currentJob.status === "completed" ? (
                    <CheckCircle2 className="h-6 w-6 text-green-500" />
                  ) : currentJob.status === "failed" ? (
                    <XCircle className="h-6 w-6 text-destructive" />
                  ) : (
                    <Loader2 className="h-6 w-6 animate-spin text-primary" />
                  )}
                  <div className="flex flex-col">
                    <Badge
                      variant={
                        currentJob.status === "completed"
                          ? "secondary"
                          : currentJob.status === "failed"
                          ? "destructive"
                          : "default"
                      }
                      className="capitalize w-fit"
                    >
                      {currentJob.status}
                    </Badge>
                    {currentJob.current_stage && currentJob.status === "running" && (
                      <span className="text-sm font-medium mt-1 text-primary animate-pulse">
                        {currentJob.current_stage}
                      </span>
                    )}
                  </div>
                </div>

                <Separator />

                {/* Job Details & Stats */}
                <div className="grid grid-cols-2 gap-4 text-sm bg-muted/30 p-4 rounded-lg">
                  <div className="space-y-1">
                    <p className="text-muted-foreground text-xs">Job ID</p>
                    <code className="text-xs">{currentJob.job_id.slice(0, 8)}...</code>
                  </div>
                  {currentJob.datasets_ingested !== undefined && (
                     <div className="space-y-1">
                       <p className="text-muted-foreground text-xs">Ingested</p>
                       <p className="font-medium">{currentJob.datasets_ingested}</p>
                     </div>
                  )}
                  {currentJob.profiles_created !== undefined && (
                     <div className="space-y-1">
                       <p className="text-muted-foreground text-xs">Profiles</p>
                       <p className="font-medium">{currentJob.profiles_created}</p>
                     </div>
                  )}
                  {currentJob.model_links_found !== undefined && (
                     <div className="space-y-1">
                       <p className="text-muted-foreground text-xs">Links Found</p>
                       <p className="font-medium">{currentJob.model_links_found}</p>
                     </div>
                  )}
                </div>

                {/* Granular Logs Timeline */}
                {currentJob.logs && currentJob.logs.length > 0 && (
                  <div className="space-y-3 mt-6">
                    <h4 className="text-sm font-semibold flex items-center gap-2">
                       Pipeline Execution Trace
                    </h4>
                    <div className="bg-zinc-950 rounded-md p-4 max-h-[300px] overflow-y-auto space-y-1.5 border">
                      {currentJob.logs.map((log, i) => {
                        const isSuccess = log.startsWith("✓");
                        const isError = log.startsWith("✗");
                        return (
                          <div key={i} className="flex gap-2 text-xs font-mono">
                            <span className="text-zinc-500 shrink-0">
                              {new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" })}
                            </span>
                            <span className={
                              isSuccess ? "text-emerald-400" : 
                              isError ? "text-rose-400" : 
                              "text-zinc-300"
                            }>
                              {log}
                            </span>
                          </div>
                        );
                      })}
                      {currentJob.status === "running" && (
                        <div className="flex gap-2 text-xs font-mono animate-pulse">
                           <span className="text-zinc-500 shrink-0">...</span>
                           <span className="text-zinc-400">Processing next step</span>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {currentJob.error && !currentJob.logs?.some(l => l.includes(currentJob.error!)) && (
                  <div className="rounded-md border border-destructive/20 bg-destructive/5 p-3">
                    <p className="text-xs text-destructive">
                      {currentJob.error}
                    </p>
                  </div>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
