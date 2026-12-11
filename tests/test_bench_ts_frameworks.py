import os

from scripts.bench_ts import cut_at_end
from scripts.bench_ts_frameworks import TASKS, check_sample

# Needs a folder with the npm packages installed (see scripts/bench_ts_frameworks.py):
#   AETHER_TS_BENCH_DIR=/path/to/folder python -m tests.test_bench_ts_frameworks
workdir = os.environ.get("AETHER_TS_BENCH_DIR")
if not workdir:
    print("skipped: set AETHER_TS_BENCH_DIR to a folder with typescript and the framework packages installed")
    raise SystemExit(0)

# A correct finish for every task. Each one must pass, and an empty answer must fail.
REFERENCE = {
    "ng_service_http": "\n    return this.http.get<Todo[]>('/api/todos');\n  }",
    "ng_signal_counter": "\n    this.count.update((c) => c + 1);\n  }",
    "ng_reactive_form": "\n    email: ['', [Validators.required, Validators.email]],\n    password: ['', [Validators.required, Validators.minLength(8)]],\n  }",
    "ng_auth_guard": "\n  const auth = inject(AuthService);\n  const router = inject(Router);\n  return auth.isLoggedIn() ? true : router.createUrlTree(['/login']);\n}",
    "ng_interceptor": "\n  const token = localStorage.getItem('token');\n  const authReq = token ? req.clone({ setHeaders: { Authorization: `Bearer ${token}` } }) : req;\n  return next(authReq);\n}",
    "nest_controller": "\n    return this.cats;\n  }",
    "nest_typeorm_service": "\n    return this.usersRepository.findOneBy({ id });\n  }",
    "typeorm_entity": "\n  @CreateDateColumn()\n  createdAt!: Date;\n}",
    "nest_dto": "\n  @IsEmail()\n  email!: string;\n\n  // the password, at least 8 characters\n  @IsString()\n  @MinLength(8)\n  password!: string;\n}",
    "nest_module": "\n  imports: [TypeOrmModule.forFeature([User])],\n  providers: [UsersService],\n  controllers: [UsersController],\n  exports: [UsersService],\n}",
    "nest_guard": "\n    const request = context.switchToHttp().getRequest();\n    return request.headers['x-api-key'] === 'secret';\n  }",
}

assert set(REFERENCE) == {task["name"] for task in TASKS}, "every task needs a reference solution"
for task in TASKS:
    body = cut_at_end(REFERENCE[task["name"]])
    assert body == REFERENCE[task["name"]], task["name"]
    passed, reason = check_sample(task, body, workdir, "reference")
    assert passed, (task["name"], reason)
    empty, _ = check_sample(task, "\n}", workdir, "empty")
    assert not empty, f"{task['name']}: an empty answer passes"
    print(f"ok  {task['name']}")
print("every reference passes tsc and the API checks, and every empty answer fails")
