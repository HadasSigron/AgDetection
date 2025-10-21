--
-- PostgreSQL database dump
--

\restrict XEpGcUrA6dv0Hpq0FBB7m5bBNnjjYCvcBxiYSw8vBl6OPfERCmMxwyn0ebitlMr

-- Dumped from database version 15.14 (Debian 15.14-1.pgdg13+1)
-- Dumped by pg_dump version 15.14 (Debian 15.14-1.pgdg13+1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: uuid-ossp; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS "uuid-ossp" WITH SCHEMA public;


--
-- Name: EXTENSION "uuid-ossp"; Type: COMMENT; Schema: -; Owner: 
--

COMMENT ON EXTENSION "uuid-ossp" IS 'generate universally unique identifiers (UUIDs)';


--
-- Name: domain_type; Type: TYPE; Schema: public; Owner: aguser
--

CREATE TYPE public.domain_type AS ENUM (
    'weed',
    'plant_disease',
    'fruit',
    'uav'
);


ALTER TYPE public.domain_type OWNER TO aguser;

--
-- Name: job_status; Type: TYPE; Schema: public; Owner: aguser
--

CREATE TYPE public.job_status AS ENUM (
    'pending',
    'running',
    'completed',
    'failed',
    'cancelled'
);


ALTER TYPE public.job_status OWNER TO aguser;

--
-- Name: model_format; Type: TYPE; Schema: public; Owner: aguser
--

CREATE TYPE public.model_format AS ENUM (
    'onnx',
    'pytorch',
    'tensorrt'
);


ALTER TYPE public.model_format OWNER TO aguser;

--
-- Name: task_type; Type: TYPE; Schema: public; Owner: aguser
--

CREATE TYPE public.task_type AS ENUM (
    'detection',
    'segmentation',
    'classification'
);


ALTER TYPE public.task_type OWNER TO aguser;

--
-- Name: update_updated_at_column(); Type: FUNCTION; Schema: public; Owner: aguser
--

CREATE FUNCTION public.update_updated_at_column() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$;


ALTER FUNCTION public.update_updated_at_column() OWNER TO aguser;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: artifacts; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.artifacts (
    id uuid DEFAULT public.uuid_generate_v4() NOT NULL,
    job_id uuid,
    name character varying(255) NOT NULL,
    type character varying(50) NOT NULL,
    path text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP
);


ALTER TABLE public.artifacts OWNER TO aguser;

--
-- Name: benchmarks; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.benchmarks (
    id uuid DEFAULT public.uuid_generate_v4() NOT NULL,
    name character varying(255) NOT NULL,
    task public.task_type NOT NULL,
    domain public.domain_type NOT NULL,
    path text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    created_by uuid,
    dataset_kind character varying(50) DEFAULT 'unknown'::character varying NOT NULL
);


ALTER TABLE public.benchmarks OWNER TO aguser;

--
-- Name: jobs; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.jobs (
    id uuid DEFAULT public.uuid_generate_v4() NOT NULL,
    run_id character varying(255) NOT NULL,
    model_id uuid,
    benchmark_id uuid,
    status public.job_status DEFAULT 'pending'::public.job_status NOT NULL,
    progress jsonb DEFAULT '{}'::jsonb,
    metrics jsonb DEFAULT '{}'::jsonb,
    config jsonb NOT NULL,
    started_at timestamp with time zone,
    completed_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    created_by uuid
);


ALTER TABLE public.jobs OWNER TO aguser;

--
-- Name: models; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.models (
    id uuid DEFAULT public.uuid_generate_v4() NOT NULL,
    name character varying(255) NOT NULL,
    task public.task_type NOT NULL,
    domain public.domain_type NOT NULL,
    format public.model_format NOT NULL,
    path text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    created_by uuid
);


ALTER TABLE public.models OWNER TO aguser;

--
-- Name: runs; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.runs (
    id integer NOT NULL,
    model_id uuid NOT NULL,
    benchmark_id uuid NOT NULL,
    status character varying(20) DEFAULT 'pending'::character varying NOT NULL,
    config jsonb NOT NULL,
    metrics jsonb,
    artifacts_path text,
    error_message text,
    runtime_sec double precision,
    started_at timestamp without time zone,
    completed_at timestamp without time zone,
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT valid_status_runs CHECK (((status)::text = ANY ((ARRAY['pending'::character varying, 'running'::character varying, 'completed'::character varying, 'failed'::character varying, 'cancelled'::character varying])::text[])))
);


ALTER TABLE public.runs OWNER TO aguser;

--
-- Name: runs_id_seq; Type: SEQUENCE; Schema: public; Owner: aguser
--

CREATE SEQUENCE public.runs_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER TABLE public.runs_id_seq OWNER TO aguser;

--
-- Name: runs_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: aguser
--

ALTER SEQUENCE public.runs_id_seq OWNED BY public.runs.id;


--
-- Name: users; Type: TABLE; Schema: public; Owner: aguser
--

CREATE TABLE public.users (
    id uuid DEFAULT public.uuid_generate_v4() NOT NULL,
    username character varying(255) NOT NULL,
    email character varying(255) NOT NULL,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP
);


ALTER TABLE public.users OWNER TO aguser;

--
-- Name: runs id; Type: DEFAULT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.runs ALTER COLUMN id SET DEFAULT nextval('public.runs_id_seq'::regclass);


--
-- Name: artifacts artifacts_job_id_name_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.artifacts
    ADD CONSTRAINT artifacts_job_id_name_key UNIQUE (job_id, name);


--
-- Name: artifacts artifacts_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.artifacts
    ADD CONSTRAINT artifacts_pkey PRIMARY KEY (id);


--
-- Name: benchmarks benchmarks_name_domain_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.benchmarks
    ADD CONSTRAINT benchmarks_name_domain_key UNIQUE (name, domain);


--
-- Name: benchmarks benchmarks_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.benchmarks
    ADD CONSTRAINT benchmarks_pkey PRIMARY KEY (id);


--
-- Name: jobs jobs_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_pkey PRIMARY KEY (id);


--
-- Name: jobs jobs_run_id_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_run_id_key UNIQUE (run_id);


--
-- Name: models models_name_domain_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

CREATE UNIQUE INDEX IF NOT EXISTS models_path_unique
  ON public.models ((lower(path)));

CREATE UNIQUE INDEX IF NOT EXISTS models_weights_sha256_unique
  ON public.models ((metadata->>'weights_sha256'))
  WHERE (metadata ? 'weights_sha256');
--
-- Name: models models_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT models_pkey PRIMARY KEY (id);


--
-- Name: runs runs_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.runs
    ADD CONSTRAINT runs_pkey PRIMARY KEY (id);


--
-- Name: users users_email_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_email_key UNIQUE (email);


--
-- Name: users users_pkey; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_pkey PRIMARY KEY (id);


--
-- Name: users users_username_key; Type: CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_username_key UNIQUE (username);


--
-- Name: idx_artifacts_job_id; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_artifacts_job_id ON public.artifacts USING btree (job_id);


--
-- Name: idx_benchmarks_dataset_kind; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_benchmarks_dataset_kind ON public.benchmarks USING btree (dataset_kind);


--
-- Name: idx_benchmarks_domain; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_benchmarks_domain ON public.benchmarks USING btree (domain);


--
-- Name: idx_benchmarks_task; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_benchmarks_task ON public.benchmarks USING btree (task);


--
-- Name: idx_benchmarks_task_domain; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_benchmarks_task_domain ON public.benchmarks USING btree (task, domain);


--
-- Name: idx_jobs_benchmark_id; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_jobs_benchmark_id ON public.jobs USING btree (benchmark_id);


--
-- Name: idx_jobs_created_at; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_jobs_created_at ON public.jobs USING btree (created_at);


--
-- Name: idx_jobs_model_id; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_jobs_model_id ON public.jobs USING btree (model_id);


--
-- Name: idx_jobs_status; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_jobs_status ON public.jobs USING btree (status);


--
-- Name: idx_models_domain; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_models_domain ON public.models USING btree (domain);


--
-- Name: idx_models_format; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_models_format ON public.models USING btree (format);


--
-- Name: idx_models_task; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_models_task ON public.models USING btree (task);


--
-- Name: idx_models_task_domain; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_models_task_domain ON public.models USING btree (task, domain);


--
-- Name: idx_runs_benchmark_id; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_runs_benchmark_id ON public.runs USING btree (benchmark_id);


--
-- Name: idx_runs_created_at; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_runs_created_at ON public.runs USING btree (created_at);


--
-- Name: idx_runs_model_id; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_runs_model_id ON public.runs USING btree (model_id);


--
-- Name: idx_runs_status; Type: INDEX; Schema: public; Owner: aguser
--

CREATE INDEX idx_runs_status ON public.runs USING btree (status);


--
-- Name: benchmarks update_benchmarks_updated_at; Type: TRIGGER; Schema: public; Owner: aguser
--

CREATE TRIGGER update_benchmarks_updated_at BEFORE UPDATE ON public.benchmarks FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: jobs update_jobs_updated_at; Type: TRIGGER; Schema: public; Owner: aguser
--

CREATE TRIGGER update_jobs_updated_at BEFORE UPDATE ON public.jobs FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: models update_models_updated_at; Type: TRIGGER; Schema: public; Owner: aguser
--

CREATE TRIGGER update_models_updated_at BEFORE UPDATE ON public.models FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: users update_users_updated_at; Type: TRIGGER; Schema: public; Owner: aguser
--

CREATE TRIGGER update_users_updated_at BEFORE UPDATE ON public.users FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: artifacts artifacts_job_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.artifacts
    ADD CONSTRAINT artifacts_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;


--
-- Name: benchmarks benchmarks_created_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.benchmarks
    ADD CONSTRAINT benchmarks_created_by_fkey FOREIGN KEY (created_by) REFERENCES public.users(id);


--
-- Name: jobs jobs_benchmark_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_benchmark_id_fkey FOREIGN KEY (benchmark_id) REFERENCES public.benchmarks(id);


--
-- Name: jobs jobs_created_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_created_by_fkey FOREIGN KEY (created_by) REFERENCES public.users(id);


--
-- Name: jobs jobs_model_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_model_id_fkey FOREIGN KEY (model_id) REFERENCES public.models(id);


--
-- Name: models models_created_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.models
    ADD CONSTRAINT models_created_by_fkey FOREIGN KEY (created_by) REFERENCES public.users(id);


--
-- Name: runs runs_benchmark_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.runs
    ADD CONSTRAINT runs_benchmark_id_fkey FOREIGN KEY (benchmark_id) REFERENCES public.benchmarks(id);


--
-- Name: runs runs_model_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: aguser
--

ALTER TABLE ONLY public.runs
    ADD CONSTRAINT runs_model_id_fkey FOREIGN KEY (model_id) REFERENCES public.models(id);


--
-- PostgreSQL database dump complete
--

\unrestrict XEpGcUrA6dv0Hpq0FBB7m5bBNnjjYCvcBxiYSw8vBl6OPfERCmMxwyn0ebitlMr

