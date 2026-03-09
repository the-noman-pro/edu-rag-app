"use client";

import { useState } from "react";
import { Search, Loader2, Sparkles, ExternalLink } from "lucide-react";
import { queryDatasets } from "@/lib/api";
import type { DatasetResult, ModelResult } from "@/types";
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

// Helper to format bytes cleanly
function formatBytes(bytes: number) {
  if (bytes < 1024) return bytes + ' B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// Helper to format parameters cleanly
function formatParameters(params: number) {
  if (params >= 1_000_000_000) return (params / 1_000_000_000).toFixed(1) + 'B';
  if (params >= 1_000_000) return (params / 1_000_000).toFixed(1) + 'M';
  if (params >= 1_000) return (params / 1_000).toFixed(1) + 'K';
  return params.toString();
}

export default function QueryPage() {
  const [question, setQuestion] = useState("");
  const [target, setTarget] = useState<"dataset" | "model">("dataset");
  const [results, setResults] = useState<(DatasetResult | ModelResult)[]>([]);
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(false);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;

    setLoading(true);
    setSearched(true);
    try {
      const data = await queryDatasets({ question, target });
      setResults(data.results);
    } catch {
      setResults([]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Page header */}
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Query</h1>
        <p className="mt-1 text-muted-foreground">
          Ask natural language questions to find datasets and their fine-tuned models.
        </p>
      </div>

      {/* Search */}
      <Card className="border-primary/20">
        <CardContent className="pt-6">
          <div className="mb-6 flex items-center gap-2">
            <Button
              variant={target === "dataset" ? "default" : "outline"}
              onClick={() => setTarget("dataset")}
              className="rounded-full"
            >
              Datasets
            </Button>
            <Button
              variant={target === "model" ? "default" : "outline"}
              onClick={() => setTarget("model")}
              className="rounded-full"
            >
              Models
            </Button>
          </div>
          <form onSubmit={handleSearch} className="flex gap-3">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                placeholder={
                  target === "dataset"
                    ? "e.g. Find high-quality medical datasets for fine-tuning"
                    : "e.g. Find highly rated text generation models by Meta"
                }
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                className="pl-10"
              />
            </div>
            <Button type="submit" disabled={loading || !question.trim()}>
              {loading ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="mr-2 h-4 w-4" />
              )}
              Search
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Results */}
      {loading && (
        <div className="flex flex-col items-center justify-center py-16">
          <div className="relative">
            <div className="h-16 w-16 rounded-full border-4 border-primary/20" />
            <div className="absolute inset-0 h-16 w-16 animate-spin rounded-full border-4 border-transparent border-t-primary" />
          </div>
          <p className="mt-4 text-sm text-muted-foreground">
            Translating, searching, re-ranking…
          </p>
        </div>
      )}

      {!loading && searched && results.length === 0 && (
        <Card>
          <CardContent className="py-12 text-center">
            <p className="text-muted-foreground">
              No matching {target === "dataset" ? "datasets" : "models"} found. Try a different query.
            </p>
          </CardContent>
        </Card>
      )}

      {!loading && results.length > 0 && (
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">
            Found {results.length} {target === "dataset" ? "dataset" : "model"}
            {results.length !== 1 ? "s" : ""}
          </p>

          {results.map((ds, idx) => (
            <Card
              key={`${ds.hf_id}-${idx}`}
              className="transition-all hover:border-primary/30 hover:shadow-md hover:shadow-primary/5"
            >
              <CardHeader>
                <div className="flex items-start justify-between">
                  <div>
                    <CardTitle className="flex items-center gap-2 text-lg">
                      <span className="flex h-6 w-6 items-center justify-center rounded-md bg-primary/10 text-xs font-bold text-primary">
                        {idx + 1}
                      </span>
                      {ds.hf_id}
                    </CardTitle>
                    <CardDescription className="mt-2 max-w-2xl">
                      {ds.summary || "No summary available."}
                    </CardDescription>
                  </div>
                  <a
                    href={
                      target === "dataset"
                        ? `https://huggingface.co/datasets/${ds.hf_id}`
                        : `https://huggingface.co/${ds.hf_id}`
                    }
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <Button variant="ghost" size="icon">
                      <ExternalLink className="h-4 w-4" />
                    </Button>
                  </a>
                </div>
              </CardHeader>
              <CardContent>
                {target === "dataset" && "task_categories" in ds && (
                  <>
                    <div className="flex flex-wrap gap-2">
                      {(ds as DatasetResult).task_categories?.map((t: string) => (
                        <Badge key={t} variant="outline">
                          {t.replace("_", " ")}
                        </Badge>
                      ))}
                    </div>

                    {/* Models associated with Dataset */}
                    {ds.models && ds.models.length > 0 && (
                      <div className="mt-4 rounded-lg border border-border/50 bg-muted/30 p-3">
                        <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                          Fine-tuned Models
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {ds.models.map((m) => (
                            <a
                              key={m.model_id}
                              href={`https://huggingface.co/${m.model_id}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 rounded-md bg-card px-2.5 py-1 text-sm transition-colors hover:bg-primary/10 hover:text-primary"
                            >
                              {m.model_id}
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
                
                {target === "model" && "architecture" in ds && (
                  <div className="flex flex-wrap gap-2">
                    {ds.pipeline_tag && (
                      <Badge variant="default" className="bg-primary/20 text-primary hover:bg-primary/30">
                        Task: {ds.pipeline_tag}
                      </Badge>
                    )}
                    {ds.architecture && (
                      <Badge variant="outline">Arch: {ds.architecture}</Badge>
                    )}
                    {ds.author && (
                      <Badge variant="outline">Author: {ds.author}</Badge>
                    )}
                    {typeof ds.disk_size_bytes === 'number' && ds.disk_size_bytes > 0 && (
                      <Badge variant="outline">
                        Size: {formatBytes(ds.disk_size_bytes)}
                      </Badge>
                    )}
                    {typeof ds.parameters === 'number' && ds.parameters > 0 && (
                      <Badge variant="outline">
                        Params: {formatParameters(ds.parameters)}
                      </Badge>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
