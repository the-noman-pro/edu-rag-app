"use client";

import { useEffect, useState, useCallback } from "react";
import { Database, ChevronLeft, ChevronRight, AlertTriangle, Trash2 } from "lucide-react";
import { getDatasets, clearDatasets } from "@/lib/api";
import type { DatasetResult } from "@/types";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const DOMAINS = [];

const TASKS = [
  "all",
  "text_classification",
  "token_classification",
  "question_answering",
  "causal_lm",
  "seq2seq_lm",
  "text_to_speech",
  "image_text_to_text",
];

const PAGE_SIZE = 10;

export default function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetResult[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const [task, setTask] = useState("all");
  const [loading, setLoading] = useState(true);
  const [isDeleting, setIsDeleting] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);

  const fetchData = useCallback(async () => {
    setLoading(true);
    try {
      const data = await getDatasets({
        task: task === "all" ? undefined : task,
        skip: page * PAGE_SIZE,
        limit: PAGE_SIZE,
      });
      setDatasets(data.datasets);
      setTotal(data.total);
    } catch {
      setDatasets([]);
      setTotal(0);
    } finally {
      setLoading(false);
    }
  }, [task, page]);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const handleClearData = async () => {
    setIsDeleting(true);
    try {
      await clearDatasets();
      setPage(0);
      await fetchData();
    } catch (err) {
      console.error("Failed to clear datasets:", err);
    } finally {
      setIsDeleting(false);
      setShowConfirm(false);
    }
  };

  const totalPages = Math.ceil(total / PAGE_SIZE);

  return (
    <div className="space-y-6">
      {/* Page header and Actions */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Datasets</h1>
          <p className="mt-1 text-muted-foreground">
            Browse and filter indexed datasets from HuggingFace.
          </p>
        </div>
        
        {total > 0 && (
          <div className="flex items-center gap-2">
            {showConfirm ? (
              <div className="flex items-center gap-2 animate-in fade-in slide-in-from-right-4">
                <span className="text-sm font-medium text-destructive flex items-center gap-1">
                  <AlertTriangle className="h-4 w-4" /> Are you sure?
                </span>
                <Button variant="ghost" size="sm" onClick={() => setShowConfirm(false)} disabled={isDeleting}>
                  Cancel
                </Button>
                <Button variant="destructive" size="sm" onClick={handleClearData} disabled={isDeleting}>
                  {isDeleting ? "Deleting..." : "Yes, Delete All"}
                </Button>
              </div>
            ) : (
              <Button variant="destructive" onClick={() => setShowConfirm(true)}>
                <Trash2 className="mr-2 h-4 w-4" />
                Clear All Data
              </Button>
            )}
          </div>
        )}
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3">

        <Select value={task} onValueChange={(v) => { setTask(v); setPage(0); }}>
          <SelectTrigger className="w-48">
            <SelectValue placeholder="Task" />
          </SelectTrigger>
          <SelectContent>
            {TASKS.map((t) => (
              <SelectItem key={t} value={t}>
                {t === "all" ? "All Tasks" : t.replace("_", " ")}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      {/* Table */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Database className="h-5 w-5 text-primary" />
            {total} Dataset{total !== 1 ? "s" : ""}
          </CardTitle>
          <CardDescription>
            Showing {page * PAGE_SIZE + 1}–
            {Math.min((page + 1) * PAGE_SIZE, total)} of {total}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {loading ? (
            <div className="space-y-2">
              {[...Array(5)].map((_, i) => (
                <Skeleton key={i} className="h-12 w-full" />
              ))}
            </div>
          ) : datasets.length === 0 ? (
            <p className="py-12 text-center text-muted-foreground">
              No datasets found. Try adjusting your filters or run an ingestion.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Dataset</TableHead>
                  <TableHead>Author</TableHead>
                  <TableHead>Supported Tasks</TableHead>
                  <TableHead className="text-right">Stats</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {datasets.map((ds) => (
                  <TableRow key={ds.hf_id}>
                    <TableCell>
                      <div>
                        <div className="flex items-center gap-2">
                          <p className="font-medium">{ds.pretty_name || ds.hf_id}</p>
                          {ds.gated && (
                            <Badge variant="destructive" className="h-4 text-[10px] px-1 animate-pulse">
                              Gated
                            </Badge>
                          )}
                        </div>
                        <p className="mt-0.5 text-xs font-mono text-muted-foreground">{ds.hf_id}</p>
                        <p className="mt-0.5 max-w-md truncate text-sm text-muted-foreground">
                          {ds.summary || "—"}
                        </p>
                      </div>
                    </TableCell>
                    <TableCell>
                      <div className="flex flex-col gap-1 text-sm">
                        {ds.author ? (
                          <span className="font-medium text-muted-foreground">@{ds.author}</span>
                        ) : (
                          <span className="text-muted-foreground">—</span>
                        )}
                        {ds.created_at && (
                          <span className="text-xs text-muted-foreground">
                            {new Date(ds.created_at).toLocaleDateString()}
                          </span>
                        )}
                      </div>
                    </TableCell>
                    <TableCell>
                      <div className="flex flex-wrap gap-1 items-start">
                        {ds.task_categories && ds.task_categories.length > 0
                          ? ds.task_categories.map((t: string, i: number) => (
                              <Badge key={`${t}-${i}`} variant="outline">
                                {t.replace("_", " ")}
                              </Badge>
                            ))
                          : <span className="text-muted-foreground">—</span>}
                      </div>
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="flex flex-col gap-1 items-end text-sm text-muted-foreground">
                        <span title="Downloads">📥 {(ds.downloads ?? 0).toLocaleString()}</span>
                        <span title="Likes">❤️ {(ds.likes ?? 0).toLocaleString()}</span>
                        {ds.tags && ds.tags.length > 0 && (
                          <span title="Tags">🏷️ {ds.tags.length}</span>
                        )}
                      </div>
                    </TableCell>

                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="mt-4 flex items-center justify-between">
              <p className="text-sm text-muted-foreground">
                Page {page + 1} of {totalPages}
              </p>
              <div className="flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  disabled={page === 0}
                >
                  <ChevronLeft className="mr-1 h-4 w-4" />
                  Previous
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  disabled={page >= totalPages - 1}
                >
                  Next
                  <ChevronRight className="ml-1 h-4 w-4" />
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
