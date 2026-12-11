"""Angular, NestJS and TypeORM benchmark: the model finishes a piece of framework code, and tsc decides.

  python -m scripts.bench_ts_frameworks --workdir /path/to/folder-with-node_modules

The work folder must have these installed (the versions the model was trained for):
  typescript@5.7 @angular/{core,common,forms,router,platform-browser}@19 rxjs@7 zone.js
  @nestjs/{common,core,typeorm}@10 typeorm@0.3 reflect-metadata class-validator class-transformer
Install them with `npm install --ignore-scripts --legacy-peer-deps`, so no package runs code on install.

A sample passes when two things hold:
  1. `tsc --noEmit --strict` finds no error in the finished file (so the imports, types and calls exist
     in those library versions);
  2. the written part uses the API the task asks for (a regular expression check, such as
     `Validators.email` or `@CreateDateColumn(`). Without this, a function that does nothing could
     still compile.

What it does not check: Angular templates (only the compiler `ngc` reads those) or that the program
runs. A pass means "type-correct and uses the right API", not "works in a browser".
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.generate import trim_at_markers
from scripts.bench_ts import cut_at_end

STUBS = {
    "user.entity.ts": (
        "import { Entity, PrimaryGeneratedColumn, Column } from 'typeorm';\n\n"
        "@Entity()\nexport class User {\n  @PrimaryGeneratedColumn() id!: number;\n"
        "  @Column() name!: string;\n  @Column() email!: string;\n}\n"
    ),
    "users.service.ts": "import { Injectable } from '@nestjs/common';\n\n@Injectable()\nexport class UsersService {}\n",
    "users.controller.ts": "import { Controller } from '@nestjs/common';\n\n@Controller('users')\nexport class UsersController {}\n",
}

TSC_FLAGS = [
    "--noEmit", "--target", "ES2022", "--module", "ESNext", "--moduleResolution", "bundler",
    "--lib", "ES2022,DOM", "--strict", "--strictPropertyInitialization", "false",
    "--experimentalDecorators", "--emitDecoratorMetadata", "--skipLibCheck",
]

TASKS = [
    dict(name="ng_service_http", kind="angular", closers="\n}", must=[r"this\.http\.get"],
         prompt="""import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface Todo {
  id: number;
  title: string;
  done: boolean;
}

@Injectable({ providedIn: 'root' })
export class TodoService {
  private http = inject(HttpClient);

  // Fetch all todos from /api/todos
  getAll(): Observable<Todo[]> {"""),
    dict(name="ng_signal_counter", kind="angular", closers="\n}", must=[r"this\.count\.(set|update)\("],
         prompt="""import { Component, signal, computed } from '@angular/core';

@Component({
  selector: 'app-counter',
  standalone: true,
  template: `<button (click)="increment()">{{ count() }}</button>`,
})
export class CounterComponent {
  count = signal(0);
  double = computed(() => this.count() * 2);

  // increase the count by one
  increment() {"""),
    dict(name="ng_reactive_form", kind="angular", closers=");\n}",
         must=[r"Validators\.required", r"Validators\.email", r"Validators\.minLength\(8\)"],
         prompt="""import { Component, inject } from '@angular/core';
import { FormBuilder, Validators } from '@angular/forms';

@Component({ selector: 'app-login', standalone: true, template: `` })
export class LoginComponent {
  private fb = inject(FormBuilder);

  // a login form: email (required, must be a valid email) and password (required, at least 8 characters)
  form = this.fb.group({"""),
    dict(name="ng_auth_guard", kind="angular", closers=";",
         must=[r"inject\(", r"isLoggedIn\(", r"\.(navigate|navigateByUrl|createUrlTree|parseUrl)\("],
         prompt="""import { inject } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';

export class AuthService {
  isLoggedIn(): boolean {
    return false;
  }
}

// Allow the route only when the user is logged in, otherwise go to /login
export const authGuard: CanActivateFn = () => {"""),
    dict(name="ng_interceptor", kind="angular", closers=";", must=[r"\.clone\(", r"Authorization", r"next\("],
         prompt="""import { HttpInterceptorFn } from '@angular/common/http';

// Add the header "Authorization: Bearer <token>" to every request. The token is in localStorage under "token".
export const authInterceptor: HttpInterceptorFn = (req, next) => {"""),
    dict(name="nest_controller", kind="nest", closers="\n}", must=[r"this\.cats"],
         prompt="""import { Controller, Get, Post, Body, Param } from '@nestjs/common';

export class CreateCatDto {
  name!: string;
  age!: number;
}

@Controller('cats')
export class CatsController {
  private cats: CreateCatDto[] = [];

  // return all the cats
  @Get()
  findAll(): CreateCatDto[] {"""),
    dict(name="nest_typeorm_service", kind="nest", closers="\n}", must=[r"this\.usersRepository\.(findOne|findOneBy)\("],
         prompt="""import { Injectable } from '@nestjs/common';
import { InjectRepository } from '@nestjs/typeorm';
import { Repository } from 'typeorm';
import { User } from './user.entity';

@Injectable()
export class UsersService {
  constructor(
    @InjectRepository(User)
    private readonly usersRepository: Repository<User>,
  ) {}

  // find one user by id
  async findOne(id: number): Promise<User | null> {"""),
    dict(name="typeorm_entity", kind="nest", closers="", must=[r"@CreateDateColumn\("],
         prompt="""import { Entity, PrimaryGeneratedColumn, Column, CreateDateColumn } from 'typeorm';

@Entity()
export class Post {
  @PrimaryGeneratedColumn()
  id!: number;

  @Column()
  title!: string;

  // the time this row was created, set automatically"""),
    dict(name="nest_dto", kind="nest", closers="", must=[r"@IsEmail\(", r"@MinLength\(8"],
         prompt="""import { IsEmail, IsString, MinLength } from 'class-validator';

export class CreateUserDto {
  // the user's email, which must be a valid email address"""),
    dict(name="nest_module", kind="nest", closers=")\nexport class UsersModule {}\n",
         must=[r"TypeOrmModule\.forFeature\(\[\s*User\s*\]\)", r"providers", r"controllers", r"exports"],
         prompt="""import { Module } from '@nestjs/common';
import { TypeOrmModule } from '@nestjs/typeorm';
import { User } from './user.entity';
import { UsersService } from './users.service';
import { UsersController } from './users.controller';

// register the User entity, provide the service, add the controller and export the service
@Module({"""),
    dict(name="nest_guard", kind="nest", closers="\n}", must=[r"switchToHttp\(\)\.getRequest", r"x-api-key"],
         prompt="""import { CanActivate, ExecutionContext, Injectable } from '@nestjs/common';

@Injectable()
export class ApiKeyGuard implements CanActivate {
  // allow the request only when the "x-api-key" header equals "secret"
  canActivate(context: ExecutionContext): boolean {"""),
]


def prepare(workdir):
    cases = Path(workdir) / "cases"
    cases.mkdir(exist_ok=True)
    for name, text in STUBS.items():
        (cases / name).write_text(text)
    return cases


def check_sample(task, body, workdir, tag):
    """Finish the file, type-check it with tsc, and test the API patterns. Returns (passed, reason)."""
    cases = prepare(workdir)
    path = cases / f"{task['name']}_{tag}.ts"
    path.write_text(task["prompt"] + body + task["closers"] + "\n")
    tsc = Path(workdir) / "node_modules" / ".bin" / "tsc"
    try:
        done = subprocess.run([str(tsc), *TSC_FLAGS, str(path)], capture_output=True, text=True,
                              timeout=180, cwd=workdir)
    except subprocess.TimeoutExpired:
        return False, "tsc timeout"
    missing = [pattern for pattern in task["must"] if not re.search(pattern, body)]
    if done.returncode != 0:
        errors = [line for line in done.stdout.splitlines() if "error TS" in line]
        first = errors[0].split("error ", 1)[-1] if errors else (done.stderr.strip().splitlines() or ["tsc failed"])[0]
        return False, f"type error: {first[:100]}"
    if missing:
        return False, f"does not use: {missing[0]}"
    return True, ""


def main():
    parser = argparse.ArgumentParser(description="Angular / NestJS / TypeORM benchmark")
    parser.add_argument("--checkpoint", default="checkpoints/aether-code-1")
    parser.add_argument("--workdir", required=True, help="a folder with the npm packages installed")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--only", default=None, help="comma separated task names")
    parser.add_argument("--show", action="store_true", help="print every finished sample")
    args = parser.parse_args()

    tasks = TASKS
    if args.only:
        wanted = args.only.split(",")
        tasks = [task for task in TASKS if task["name"] in wanted]

    model, tokenizer = load_checkpoint(args.checkpoint)
    results = []
    for task in tasks:
        start = time.time()
        outcomes, reasons = [], []
        for number in range(args.samples):
            prompt_ids = mx.array([tokenizer.encode(task["prompt"])])
            generated = model.generate(
                prompt_ids, args.max_new_tokens, args.temperature, args.top_k, args.repetition_penalty,
            )
            text = trim_at_markers(tokenizer.decode(generated[0, prompt_ids.shape[1]:].tolist()))
            body = cut_at_end(text)
            if body is None:
                passed, reason, body = False, "the code never ends", text
            else:
                passed, reason = check_sample(task, body, args.workdir, number)
            outcomes.append(passed)
            if not passed:
                reasons.append(reason)
            if args.show:
                print(("PASS\n" if passed else f"FAIL ({reason})\n") + task["prompt"] + body + task["closers"] + "\n")
        results.append((task, sum(outcomes) / len(outcomes)))
        print(f"{sum(outcomes)}/{len(outcomes)}  {task['kind']:<8} {task['name']:<22} {reasons[0] if reasons else ''}  ({time.time() - start:.0f}s)", flush=True)

    for kind in ("angular", "nest"):
        mine = [rate for task, rate in results if task["kind"] == kind]
        if mine:
            print(f"{kind}: {100 * sum(mine) / len(mine):.0f}% over {len(mine)} tasks")
    total = sum(rate for _, rate in results)
    print(f"all: {100 * total / len(results):.0f}% over {len(results)} tasks, {args.samples} samples each")


if __name__ == "__main__":
    main()
