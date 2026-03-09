"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  Database,
  Cpu,
  GitBranch,
  ArrowUpRight,
  RefreshCw,
} from "lucide-react";
import Link from "next/link";
import { getHealth, getDatasets } from "@/lib/api";
import type { HealthResponse, DatasetResult } from "@/types";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export default function DashboardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetResult[]>([]);
  const [totalDatasets, setTotalDatasets] = useState(0);
  const [loading, setLoading] = useState(true);

  const fetchData = async () => {
    setLoading(true);
    try {
      const [h, d] = await Promise.all([
        getHealth().catch(() => null),
        getDatasets({ limit: 5 }).catch(() => ({ datasets: [], total: 0, count: 0 })),
      ]);
      setHealth(h);
      setDatasets(d.datasets);
      setTotalDatasets(d.total);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  return (
    <div className="space-y-8">
      {/* Page header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Dashboard</h1>
          <p className="mt-1 text-muted-foreground">
            DataLoom pipeline overview and system health.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={fetchData} disabled={loading}>
          <RefreshCw className={`mr-2 h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

      {/* Stats grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatsCard
          title="System Status"
          value={health ? "Operational" : "—"}
          description={health?.version || "Loading..."}
          icon={Activity}
          loading={loading}
          variant={health?.status === "healthy" ? "success" : "default"}
        />
        <StatsCard
          title="Database"
          value={health?.database === "connected" ? "Connected" : "—"}
          description="PostgreSQL + pgvector"
          icon={Database}
          loading={loading}
          variant={health?.database === "connected" ? "success" : "default"}
        />
        <StatsCard
          title="Datasets Indexed"
          value={totalDatasets.toString()}
          description="Profiled and searchable"
          icon={Cpu}
          loading={loading}
        />
        <StatsCard
          title="Pipeline Agents"
          value="5"
          description="Ingestion → Retrieval"
          icon={GitBranch}
          loading={loading}
        />
      </div>

      {/* Recent datasets */}
      <Card>
        <CardHeader className="flex flex-row items-center justify-between">
          <div>
            <CardTitle>Recent Datasets</CardTitle>
            <CardDescription>
              Latest indexed datasets from HuggingFace.
            </CardDescription>
          </div>
          <Link href="/datasets">
            <Button variant="ghost" size="sm">
              View all
              <ArrowUpRight className="ml-1 h-3 w-3" />
            </Button>
          </Link>
        </CardHeader>
        <CardContent>
          {loading ? (
            <div className="space-y-3">
              {[...Array(3)].map((_, i) => (
                <Skeleton key={i} className="h-16 w-full" />
              ))}
            </div>
          ) : datasets.length === 0 ? (
            <p className="py-8 text-center text-muted-foreground">
              No datasets yet. Run an{" "}
              <Link href="/ingest" className="text-primary hover:underline">
                ingestion pipeline
              </Link>{" "}
              to get started.
            </p>
          ) : (
            <div className="space-y-3">
              {datasets.map((ds) => (
                <div
                  key={ds.hf_id}
                  className="flex items-center justify-between rounded-lg border border-border/50 p-4 transition-colors hover:bg-muted/50"
                >
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-medium">{ds.hf_id}</p>
                    <p className="mt-0.5 truncate text-sm text-muted-foreground">
                      {ds.summary || "No summary available"}
                    </p>
                  </div>
                  <div className="ml-4 flex items-center gap-2">
                    {ds.license && (
                      <Badge variant="secondary">{ds.license}</Badge>
                    )}
                    {ds.task_categories && ds.task_categories.length > 0 && (
                      <Badge variant="outline">{ds.task_categories[0].replace("_", " ")}</Badge>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

/* ---- Stats card sub-component ---- */

function StatsCard({
  title,
  value,
  description,
  icon: Icon,
  loading,
  variant = "default",
}: {
  title: string;
  value: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  loading: boolean;
  variant?: "default" | "success";
}) {
  return (
    <Card>
      <CardContent className="pt-6">
        <div className="flex items-center justify-between">
          <div className="space-y-1">
            <p className="text-sm text-muted-foreground">{title}</p>
            {loading ? (
              <Skeleton className="h-7 w-24" />
            ) : (
              <p className="text-2xl font-bold">{value}</p>
            )}
            <p className="text-xs text-muted-foreground">{description}</p>
          </div>
          <div
            className={`flex h-10 w-10 items-center justify-center rounded-lg ${
              variant === "success"
                ? "bg-green-500/10 text-green-500"
                : "bg-primary/10 text-primary"
            }`}
          >
            <Icon className="h-5 w-5" />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
